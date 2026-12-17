# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Implements tests for timeline normalization.

These tests exercise timeline normalization using the pass, followed by canonicalization to
ensure that the time values are properly resolved and simplified.

Some things that are tested are:

* Situations where time is completely deterministic gets resolved to constant times.
* Situations with a variable time (e.g. through a function argument or loop) gets resolved
  into expressions over times, but all synchronizes are rewritten to wait instructions where
  possible.
* Operations with unknown timing semantics result in affected frames being unknown, and
  synchronizes on those frames remain.
* Operations with bodies, such as control flows, means that we treat all frames as unknown,
  meaning that synchronizes on those frames remain.
* Synchronizing unknowns cause them to become known relative to each other, allowing us to
  resolve subsequent synchronizes between them to constants.
* Block argument frames are treated as unknowns.
* A ``pulse.parallel`` region advances its frame by its longest lane, pads its other lanes
  to that length, and leaves other frames' timing known.
"""

import numpy as np
import pytest
from xdsl.dialects.arith import ConstantOp as ArithConstantOp
from xdsl.dialects.builtin import IntegerAttr, ModuleOp, StringAttr, i32
from xdsl.dialects.func import ReturnOp
from xdsl.dialects.scf import ForOp, YieldOp
from xdsl.ir import Block, Operation, Region, SSAValue
from xdsl.irdl import (
    IRDLOperation,
    irdl_op_definition,
    region_def,
    var_operand_def,
    var_result_def,
)
from xdsl.rewriter import InsertPoint
from xdsl.transforms.canonicalize import CanonicalizePass

from qat.experimental.dialect.pulse.ir import (
    AcquireOp,
    AddOp,
    AmplitudeAttr,
    ConstantOp,
    CreateFrameOp,
    FrameType,
    FrequencyAttr,
    MaxTimeOp,
    ParallelOp,
    PhaseAttr,
    PhaseSetOp,
    PhaseShiftOp,
    Pulse,
    PulseOp,
    SampledWaveformAttr,
    SquareWaveformOp,
    SubOp,
    SynchronizeOp,
    TimeAttr,
    TimeType,
    WaitOp,
    WaveformType,
    YieldOp as PulseYieldOp,
)
from qat.experimental.dialect.pulse.transforms.timeline_normalization import (
    TimelineNormalization,
    _SynchronizeCandidate,
    _TimeExpression,
)

from tests.unit.experimental.dialect.pulse.helpers import (
    build_readout_region,
    build_wait_region,
)
from tests.unit.utils.ir import (
    build_module_from_ops,
    build_module_with_arguments,
    create_context,
)

_CONTEXT = create_context(Pulse)


def _make_block_with_frames(num_frames: int) -> tuple[list[Operation], list[SSAValue]]:
    """Helper function to initialize frame ops and return them with their frame SSA
    values."""

    ops = []
    frames = []
    for i in range(num_frames):
        freq_op = ConstantOp(value=FrequencyAttr(5.5e9))
        frame_op = CreateFrameOp(freq_op.result, StringAttr(f"port{i}"))
        ops.extend([freq_op, frame_op])
        frames.append(frame_op.result)
    return ops, frames


def _get_ops_of_types(
    module: ModuleOp, op_types: type[Operation] | list[type[Operation]]
) -> dict[type[Operation], list[Operation]]:
    """Helper function to get all operations of a given type or types from a module."""

    if isinstance(op_types, type):
        op_types = [op_types]

    ops = {op_type: [] for op_type in op_types}
    for op in module.walk():
        for op_type in op_types:
            if isinstance(op, op_type):
                ops[op_type].append(op)
    return ops


def _track_lineage_of_frame(frame: SSAValue) -> list[Operation]:
    """Helper function to track the lineage of a frame through the program, returning the
    list of operations that the frame goes through."""

    lineage = []
    current_frame = frame
    while current_frame.uses.get_length() > 0:
        assert current_frame.uses.get_length() == 1, (
            "Expected the frame to have only one use, otherwise the lineage is ambiguous."
        )
        use = next(iter(current_frame.uses))
        op = use.operation
        lineage.append(op)
        current_frame = op.results[op.operands.index(current_frame)]
    return lineage


class TestTimelineNormalizationWithKeyOperations:
    """Tests the standard operations from the pulse dialect that are expected to have well
    defined timing semantics.

    By testing these operations individually we can test the bigger picture behaviour in
    other tests without worrying about the details of how these operations are handled.
    """

    def test_with_no_sync_ops_does_not_change_program(self):
        """Tests that if there are no synchronize operations, then the program is not
        changed by the pass."""

        ops, _ = _make_block_with_frames(2)
        module_op = build_module_from_ops(ops)
        _, clone_module_op = TimelineNormalization().apply_to_clone(_CONTEXT, module_op)
        assert module_op.is_structurally_equivalent(clone_module_op)

    def test_replaces_candidates_in_reverse_order_to_preserve_insertion_points(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        ops, frames = _make_block_with_frames(2)
        early_sync = SynchronizeOp(*frames)
        late_sync = SynchronizeOp(*early_sync.results)
        module_op = build_module_from_ops([*ops, early_sync, late_sync])

        # The later candidate needs to materialize before early_sync. Replacing early_sync
        # first detaches that insertion point before the expression can be materialized.
        candidates = [
            _SynchronizeCandidate(early_sync, [None, None]),
            _SynchronizeCandidate(
                late_sync,
                [
                    _TimeExpression.constant(
                        TimeAttr(64_000), InsertPoint.before(early_sync)
                    ),
                    None,
                ],
            ),
        ]
        monkeypatch.setattr(
            TimelineNormalization,
            "_get_candidates",
            lambda self, operation: candidates,
        )

        TimelineNormalization().apply(_CONTEXT, module_op)

        assert not _get_ops_of_types(module_op, SynchronizeOp)[SynchronizeOp]

    def test_with_pulse_op_increments_frame_time(self):
        """Tests that a frame operation with a pulse op increments the time of the frame by
        the duration of the pulse."""

        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op = PulseOp(frames[0], square_op.result)
        sync_op = SynchronizeOp(frames[1], pulse_op.result)

        module_op = build_module_from_ops(
            ops + [time_op, amp_op, square_op, pulse_op, sync_op]
        )
        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check that the pulse operation has been resolved to a pulse with a known duration
        ops = _get_ops_of_types(module_op, [PulseOp, SynchronizeOp, WaitOp])
        assert len(ops[PulseOp]) == 1
        assert ops[PulseOp][0].waveform.owner == square_op
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 1
        assert ops[WaitOp][0].duration.owner == time_op
        assert ops[WaitOp][0].frame == frames[1]

    def test_with_sampled_waveform_increments_frame_time(self):
        """Tests that a frame operation with a pulse op with a sampled waveform increments
        the time of the frame by the duration of the sampled waveform."""

        ops, frames = _make_block_with_frames(2)
        samples = np.linspace(0, 1, 64)
        sample_time = TimeAttr(1_000)
        width = TimeAttr(64_000)
        sampled_waveform_op = ConstantOp(
            SampledWaveformAttr(samples=samples, sample_time=sample_time, width=width)
        )
        pulse_op = PulseOp(frames[0], sampled_waveform_op.result)
        sync_op = SynchronizeOp(frames[1], pulse_op.result)

        module_op = build_module_from_ops(ops + [sampled_waveform_op, pulse_op, sync_op])
        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check that the pulse operation has been resolved to a pulse with a known duration
        ops = _get_ops_of_types(module_op, [PulseOp, SynchronizeOp, WaitOp])
        assert len(ops[PulseOp]) == 1
        assert ops[PulseOp][0].waveform.owner == sampled_waveform_op
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 1
        constant_time_op = ops[WaitOp][0].duration.owner
        assert isinstance(constant_time_op, ConstantOp)
        assert constant_time_op.value.value.data == 64_000

    def test_with_acquire_op_increments_frame_time(self):
        """Tests that a frame operation with an acquire op increments the time of the frame
        by the duration of the acquire."""

        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        acquire_op = AcquireOp(frames[0], time_op.result)
        sync_op = SynchronizeOp(frames[1], acquire_op.frame_result)

        module_op = build_module_from_ops(ops + [time_op, acquire_op, sync_op])
        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check that the acquire operation has been resolved to an acquire with a known
        # duration
        ops = _get_ops_of_types(module_op, [AcquireOp, SynchronizeOp, WaitOp])
        assert len(ops[AcquireOp]) == 1
        assert ops[AcquireOp][0].duration.owner == time_op
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 1
        assert ops[WaitOp][0].duration.owner == time_op
        assert ops[WaitOp][0].frame == frames[1]

    def test_with_wait_op_increments_frame_time(self):
        """Tests that a frame operation with a wait op increments the time of the frame by
        the duration of the wait."""

        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        wait_op = WaitOp(frames[0], time_op.result)
        sync_op = SynchronizeOp(frames[1], wait_op.result)

        module_op = build_module_from_ops(ops + [time_op, wait_op, sync_op])
        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check that the wait operation has been resolved to a wait with a known duration
        ops = _get_ops_of_types(module_op, [WaitOp, SynchronizeOp])
        assert len(ops[WaitOp]) == 2
        assert ops[WaitOp][0].duration.owner == time_op
        assert ops[WaitOp][1].duration.owner == time_op
        assert len(ops[SynchronizeOp]) == 0
        assert {wait.frame for wait in ops[WaitOp]} == {frames[0], frames[1]}

    def test_with_phase_operations_does_not_advance_frame_time(self):
        """Tests that frame operations with phase operations do not advance the time of the
        frame, since phase operations are expected to be instantaneous."""

        ops, frames = _make_block_with_frames(2)
        phase_op = ConstantOp(PhaseAttr(0.25))
        phase_shift_op = PhaseShiftOp(frames[0], phase_op.result)
        phase_set_op = PhaseSetOp(frames[1], phase_op.result)
        sync_op = SynchronizeOp(phase_shift_op.result, phase_set_op.result)
        phase_set_op_2 = PhaseSetOp(sync_op.frames[0], phase_op.result)
        phase_shift_op_2 = PhaseShiftOp(sync_op.frames[1], phase_op.result)

        module_op = build_module_from_ops(
            [
                *ops,
                phase_op,
                phase_shift_op,
                phase_set_op,
                sync_op,
                phase_set_op_2,
                phase_shift_op_2,
            ]
        )
        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check that the phase shift operation has been resolved to a phase shift with a
        # known phase
        ops = _get_ops_of_types(
            module_op, [PhaseShiftOp, PhaseSetOp, SynchronizeOp, WaitOp]
        )
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 0
        assert len(ops[PhaseShiftOp]) == 2
        assert len(ops[PhaseSetOp]) == 2
        assert ops[PhaseShiftOp] == [phase_shift_op, phase_shift_op_2]
        assert ops[PhaseSetOp] == [phase_set_op, phase_set_op_2]

    def test_with_outer_for_loop_resolves_as_expected(self):
        """Tests that if we have an outer for loop, then all synchronizes inside the loop
        resolve to waits.

        Essentially meaning that the loop is of no consequence, since it surrounds the
        quantum kernel.
        """

        # Make the inner loop
        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op = PulseOp(frames[0], square_op.result)
        sync_op = SynchronizeOp(frames[1], pulse_op.result)
        for_body = ops + [time_op, amp_op, square_op, pulse_op, sync_op]
        for_body = Block(for_body, arg_types=(i32,))

        # Create the loop
        lower_op = ArithConstantOp(IntegerAttr(0, i32))
        upper_op = ArithConstantOp(IntegerAttr(10, i32))
        step_op = ArithConstantOp(IntegerAttr(1, i32))
        for_op = ForOp(
            lb=lower_op.result,
            ub=upper_op.result,
            step=step_op.result,
            iter_args=[],
            body=for_body,
        )

        module_op = build_module_from_ops([for_op])
        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check the body is still in the op
        module_ops = _get_ops_of_types(module_op, [ForOp, WaitOp, SynchronizeOp])
        assert len(module_ops[ForOp]) == 1
        for_block = module_ops[ForOp][0].regions[0].blocks[0]
        assert len(for_block.ops) == 9

        # Check there is a single wait op, and it lives in the for block
        assert len(module_ops[SynchronizeOp]) == 0
        assert len(module_ops[WaitOp]) == 1
        wait_op = module_ops[WaitOp][0]
        assert wait_op.parent == for_block
        assert wait_op.duration.owner == time_op


class TestTimelineNormalizationResolvesAllSynchronizesToConstants:
    """This tests a number of situations where we expect every synchronize to be resolved to
    a constant time.

    Many of the tests will inspect the IR after applying the pass, looking at the algebraic
    expressions created, and then also inspect after applying canonicalization to inspect
    the constants are as expected.

    Sets up and durations just using square waveforms to distinguish from lowered waits.
    Doesn't get too concerned with phase operations, as they're tested separately. This test
    just concerns whether timing is resolved to deterministic expressions.
    """

    @staticmethod
    def _apply_canonicalization_and_check_ops_and_times_are_as_expected(
        module_op: ModuleOp,
        frames: list[SSAValue],
        expected_ops: dict[SSAValue, list[type[Operation]]],
        expected_times: dict[SSAValue, list[int]],
    ):
        """Helper function to apply canonicalization to a module, and check that the
        expected operations and times are as expected."""

        CanonicalizePass().apply(_CONTEXT, module_op)
        for frame in frames:
            ops = expected_ops[frame]
            times = expected_times[frame]
            for i in range(len(ops)):
                assert frame.uses.get_length() == 1
                op = next(iter(frame.uses)).operation
                assert isinstance(op, ops[i])
                if ops[i] == WaitOp:
                    assert isinstance(op.duration.owner, ConstantOp)
                    assert op.duration.owner.value.value.data == times[i]
                elif ops[i] == PulseOp:
                    assert isinstance(op.waveform.owner, SquareWaveformOp)
                    assert isinstance(op.waveform.owner.width.owner, ConstantOp)
                    assert op.waveform.owner.width.owner.value.value.data == times[i]
                else:
                    raise ValueError(f"Unexpected operation type {ops[i]} in expected ops.")
                frame = op.result

    def test_two_frames_with_one_zero_time_resolves_into_correct_times(self):
        """Creates a program with two frames, where one evolves by no time, and the other
        evolves under multiple time operations, and applies synchronization.

        Tests that the synchronization resolves to a single wait on the second frame, with
        an operand that is an addition over the two time operations.
        """

        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op = PulseOp(frames[1], square_op.result)
        time_op_2 = ConstantOp(TimeAttr(128_000))
        amp_op_2 = ConstantOp(AmplitudeAttr(1.0))
        square_op_2 = SquareWaveformOp(time_op_2.result, amp_op_2.result)
        pulse_op_2 = PulseOp(pulse_op.result, square_op_2.result)
        sync_op = SynchronizeOp(frames[0], pulse_op_2.result)

        module_op = build_module_from_ops(
            ops
            + [
                time_op,
                amp_op,
                square_op,
                pulse_op,
                time_op_2,
                amp_op_2,
                square_op_2,
                pulse_op_2,
                sync_op,
            ]
        )
        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check that the synchronize has been resolved to a wait on the second frame, with
        # an operand that is an addition over the two time operations.
        ops = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp, AddOp])
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 1
        assert len(ops[AddOp]) == 1

        # Checks that the lowered ops are as expected
        lowered_wait_op = ops[WaitOp][0]
        lowered_add_op = ops[AddOp][0]
        assert lowered_wait_op.frame == frames[0]
        assert lowered_wait_op.duration == lowered_add_op.results[0]
        assert set(lowered_add_op.operands) == {time_op.result, time_op_2.result}

        # Run canonicalization and check it simplifies nicely
        CanonicalizePass().apply(_CONTEXT, module_op)
        assert isinstance(lowered_wait_op.duration.owner, ConstantOp)
        assert lowered_wait_op.duration.owner.value.value.data == 192_000

    def test_two_frames_with_equal_time_removes_synchronize_operation_with_no_waits(self):
        """Creates a program with two frames, where both evolve under the same time
        operation, and applies synchronization.

        Since we know from resolved timing expressions that the two frames evolve under the
        same times, we expect the synchronization is redundant, and simply gets removed.
        """

        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op_1 = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op_1 = PulseOp(frames[0], square_op_1.result)
        square_op_2 = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op_2 = PulseOp(frames[1], square_op_2.result)
        sync_op = SynchronizeOp(pulse_op_1.result, pulse_op_2.result)

        module_op = build_module_from_ops(
            ops
            + [time_op, amp_op, square_op_1, pulse_op_1, square_op_2, pulse_op_2, sync_op]
        )
        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check that the synchronize has been removed because the frame times are equal.
        ops = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp, PulseOp])
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 0
        assert set(ops[PulseOp]) == {pulse_op_1, pulse_op_2}

    def test_two_frames_with_equal_sum_of_times_resolves_into_zero_time_waits(self):
        """Creates a program with two frames, where both evolve under different time
        operations, but the sum of the time operations is the same for both frames, and
        applies synchronization.

        Since we know from resolved timing expressions that the two frames evolve under the
        same total time, we expect the synchronization to resolve to a wait with a constant
        zero time.
        """

        ops, frames = _make_block_with_frames(2)
        time_op_1 = ConstantOp(TimeAttr(64_000))
        time_op_2 = ConstantOp(TimeAttr(128_000))
        time_op_3 = ConstantOp(TimeAttr(192_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op_1 = SquareWaveformOp(time_op_1.result, amp_op.result)
        pulse_op_1 = PulseOp(frames[0], square_op_1.result)
        square_op_2 = SquareWaveformOp(time_op_2.result, amp_op.result)
        pulse_op_2 = PulseOp(pulse_op_1.result, square_op_2.result)
        square_op_3 = SquareWaveformOp(time_op_3.result, amp_op.result)
        pulse_op_3 = PulseOp(frames[1], square_op_3.result)
        sync_op = SynchronizeOp(pulse_op_2.result, pulse_op_3.result)

        module_op = build_module_from_ops(
            ops
            + [
                time_op_1,
                time_op_2,
                time_op_3,
                amp_op,
                square_op_1,
                pulse_op_1,
                square_op_2,
                pulse_op_2,
                square_op_3,
                pulse_op_3,
                sync_op,
            ]
        )
        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check that the synchronize has been resolved into two waits.
        ops = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 2

        # Check the wait ops are subtractions
        wait_op_4 = ops[WaitOp][0]
        wait_op_5 = ops[WaitOp][1]

        # Check the wait operations take on the same frames
        last_frames = {pulse_op_2.result, pulse_op_3.result}
        assert last_frames == {wait_op_4.frame, wait_op_5.frame}

        # Check the durations are the expected expressions
        sub_op_1 = wait_op_4.duration.owner
        sub_op_2 = wait_op_5.duration.owner
        assert isinstance(wait_op_4.duration.owner, SubOp)
        assert isinstance(wait_op_5.duration.owner, SubOp)
        assert isinstance(sub_op_1.lhs.owner, MaxTimeOp)
        assert isinstance(sub_op_2.lhs.owner, MaxTimeOp)
        assert sub_op_1.lhs.owner is sub_op_2.lhs.owner
        assert any(isinstance(sub_op.rhs.owner, AddOp) for sub_op in [sub_op_1, sub_op_2])
        assert any(sub_op.rhs.owner is time_op_3 for sub_op in [sub_op_1, sub_op_2])

        self._apply_canonicalization_and_check_ops_and_times_are_as_expected(
            module_op,
            frames,
            {frames[0]: [PulseOp, PulseOp], frames[1]: [PulseOp]},
            {frames[0]: [64_000, 128_000], frames[1]: [192_000]},
        )

    def test_multiple_synchronizations_on_two_frames_resolves_into_correct_times(self):
        """Creates a program with two frames, where both evolve under different time
        operations, and with many synchronizations between them.

        Makes sure that all synchronizations resolve into Waits, and that the time operands
        of the synchronizes are the expected deterministic expressions.
        """

        time_1 = 60_000
        time_2 = 132_000
        time_3 = 234_000

        ops, frames = _make_block_with_frames(2)
        time_op_1 = ConstantOp(TimeAttr(time_1))
        time_op_2 = ConstantOp(TimeAttr(time_2))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op_1 = SquareWaveformOp(time_op_1.result, amp_op.result)
        pulse_op_1 = PulseOp(frames[0], square_op_1.result)
        square_op_2 = SquareWaveformOp(time_op_2.result, amp_op.result)
        pulse_op_2 = PulseOp(frames[1], square_op_2.result)
        sync_op_1 = SynchronizeOp(pulse_op_1.result, pulse_op_2.result)
        time_op_3 = ConstantOp(TimeAttr(time_3))
        amp_op_3 = ConstantOp(AmplitudeAttr(1.0))
        square_op_3 = SquareWaveformOp(time_op_3.result, amp_op_3.result)
        pulse_op_3 = PulseOp(sync_op_1.result[0], square_op_3.result)

        sync_op_2 = SynchronizeOp(pulse_op_3.result, sync_op_1.result[1])

        module_op = build_module_from_ops(
            ops
            + [
                time_op_1,
                time_op_2,
                amp_op,
                square_op_1,
                pulse_op_1,
                square_op_2,
                pulse_op_2,
                sync_op_1,
                time_op_3,
                amp_op_3,
                square_op_3,
                pulse_op_3,
                sync_op_2,
            ]
        )
        TimelineNormalization().apply(_CONTEXT, module_op)

        ops = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 3

        lineage_0 = _track_lineage_of_frame(frames[0])
        assert len(lineage_0) == 3
        assert lineage_0[0] is pulse_op_1
        assert isinstance(lineage_0[1], WaitOp)
        duration = lineage_0[1].duration
        assert isinstance(duration.owner, SubOp)
        max_op_1 = duration.owner.lhs.owner
        assert isinstance(max_op_1, MaxTimeOp)
        assert len(max_op_1.times) == 2
        assert {duration.owner for duration in max_op_1.times} == {time_op_1, time_op_2}
        assert duration.owner.rhs.owner == time_op_1
        assert lineage_0[2] is pulse_op_3

        lineage_1 = _track_lineage_of_frame(frames[1])
        assert len(lineage_1) == 3
        assert lineage_1[0] is pulse_op_2
        assert isinstance(lineage_1[1], WaitOp)
        duration = lineage_1[1].duration
        assert isinstance(duration.owner, SubOp)
        assert duration.owner.lhs.owner == max_op_1
        assert duration.owner.rhs.owner == time_op_2
        assert isinstance(lineage_1[2], WaitOp)
        assert lineage_1[2].duration.owner is time_op_3

        CanonicalizePass().apply(_CONTEXT, module_op)
        self._apply_canonicalization_and_check_ops_and_times_are_as_expected(
            module_op,
            frames,
            {frames[0]: [PulseOp, WaitOp, PulseOp], frames[1]: [PulseOp, WaitOp]},
            {frames[0]: [time_1, time_2 - time_1, time_3], frames[1]: [time_2, time_3]},
        )

    def test_many_frames_simplifies_down_as_expected_after_canonicalization(self):
        """Creates a program with many frames, and different many different synchronization
        groups, and checks the results are entirely as expected."""

        times = [34_000, 78_000, 23_000, 46_000, 102_000, 4_000]

        ops, frames = _make_block_with_frames(5)
        time_ops = [ConstantOp(TimeAttr(time)) for time in times]
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_ops = [
            SquareWaveformOp(time_op.result, amp_op.result) for time_op in time_ops
        ]

        pulse_on_frame_1_1 = PulseOp(frames[0], square_ops[0].result)
        pulse_on_frame_1_2 = PulseOp(pulse_on_frame_1_1.result, square_ops[1].result)
        pulse_on_frame_2_1 = PulseOp(frames[1], square_ops[2].result)
        synchronize_op_1_2 = SynchronizeOp(
            pulse_on_frame_1_2.result, pulse_on_frame_2_1.result
        )
        pulse_on_frame_3_1 = PulseOp(frames[2], square_ops[3].result)
        synchronize_op_2_3 = SynchronizeOp(
            synchronize_op_1_2.result[1], pulse_on_frame_3_1.result
        )
        synchronize_op_1_4 = SynchronizeOp(synchronize_op_1_2.result[0], frames[3])
        pulse_on_frame_4_1 = PulseOp(synchronize_op_1_4.result[1], square_ops[4].result)
        pulse_on_frame_1_3 = PulseOp(synchronize_op_1_4.result[0], square_ops[5].result)
        synchronize_all_op = SynchronizeOp(
            pulse_on_frame_1_3.result,
            synchronize_op_2_3.result[0],
            synchronize_op_2_3.result[1],
            pulse_on_frame_4_1.result,
            frames[4],
        )

        module_op = build_module_from_ops(
            ops
            + [
                *time_ops,
                amp_op,
                *square_ops,
                pulse_on_frame_1_1,
                pulse_on_frame_1_2,
                pulse_on_frame_2_1,
                synchronize_op_1_2,
                pulse_on_frame_3_1,
                synchronize_op_2_3,
                synchronize_op_1_4,
                pulse_on_frame_4_1,
                pulse_on_frame_1_3,
                synchronize_all_op,
            ]
        )
        TimelineNormalization().apply(_CONTEXT, module_op)

        expected_ops = {
            frames[0]: [PulseOp, PulseOp, PulseOp, WaitOp],
            frames[1]: [PulseOp, WaitOp, WaitOp],
            frames[2]: [PulseOp, WaitOp, WaitOp],
            frames[3]: [WaitOp, PulseOp],
            frames[4]: [WaitOp],
        }
        expected_times = {
            frames[0]: [times[0], times[1], times[5], times[4] - times[5]],
            frames[1]: [times[2], times[0] + times[1] - times[2], times[4]],
            frames[2]: [times[3], times[0] + times[1] - times[3], times[4]],
            frames[3]: [times[0] + times[1], times[4]],
            frames[4]: [times[0] + times[1] + times[4]],
        }
        assert len({sum(times) for times in expected_times.values()}) == 1
        self._apply_canonicalization_and_check_ops_and_times_are_as_expected(
            module_op, frames, expected_ops, expected_times
        )


class TestTimelineNormalizationWithNonConstantTimes:
    """Tests timeline normalization when one or more times are not constant.

    Tests this where times emerge as function arguments or from loop arguments, and mixes
    constant times within the program to ensure that we can still resolve as much as
    possible.
    """

    def test_function_with_single_time_argument_resolves_as_expected(self):
        """Tests a function with a single time argument.

        It uses two frames, doing the variable time on one frame, and nothing on the other.
        It then applies a synchronization, followed by a constant time on both frames, and a
        second synchronization. We expect the first synchronization to resolve to a wait
        with the variable time, and the second synchronization to resolve waits that only
        depend on the constants.
        """

        module, arguments, builder = build_module_with_arguments(TimeType())
        time_arg = arguments[0]
        ops, frames = _make_block_with_frames(2)

        amp_op = ConstantOp(AmplitudeAttr(1.0))
        waveform_op_1 = SquareWaveformOp(time_arg, amp_op.result)
        pulse_op = PulseOp(frames[0], waveform_op_1.result)
        sync_op_1 = SynchronizeOp(frames[1], pulse_op.result)
        time_op_1 = ConstantOp(TimeAttr(64_000))
        time_op_2 = ConstantOp(TimeAttr(128_000))
        waveform_op_2 = SquareWaveformOp(time_op_1.result, amp_op.result)
        waveform_op_3 = SquareWaveformOp(time_op_2.result, amp_op.result)
        pulse_op_2 = PulseOp(sync_op_1.result[0], waveform_op_2.result)
        pulse_op_3 = PulseOp(sync_op_1.result[1], waveform_op_3.result)
        sync_op_2 = SynchronizeOp(pulse_op_2.result, pulse_op_3.result)

        ops += [
            amp_op,
            waveform_op_1,
            pulse_op,
            sync_op_1,
            time_op_1,
            time_op_2,
            waveform_op_2,
            waveform_op_3,
            pulse_op_2,
            pulse_op_3,
            sync_op_2,
        ]
        for op in ops:
            builder.insert(op)

        TimelineNormalization().apply(_CONTEXT, module)

        # Check synchronises are resolved
        ops = _get_ops_of_types(module, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 3

        # Check the lineage of the first frame
        lineage_0 = _track_lineage_of_frame(frames[0])
        assert len(lineage_0) == 3
        assert lineage_0[0] is pulse_op
        assert lineage_0[1] is pulse_op_3
        assert isinstance(lineage_0[2], WaitOp)
        duration = lineage_0[2].duration.owner
        assert isinstance(duration, SubOp)
        assert duration.rhs.owner == time_op_2
        assert isinstance(duration.lhs.owner, MaxTimeOp)
        max_op = duration.lhs.owner
        assert len(max_op.times) == 2
        assert {time_op_1, time_op_2} == {time.owner for time in max_op.times}

        # Check the lineage of the second frame
        lineage_1 = _track_lineage_of_frame(frames[1])
        assert len(lineage_1) == 3
        assert isinstance(lineage_1[0], WaitOp)
        assert lineage_1[0].duration == time_arg
        assert lineage_1[1] is pulse_op_2
        assert isinstance(lineage_1[2], WaitOp)
        duration = lineage_1[2].duration.owner
        assert isinstance(duration, SubOp)
        assert duration.rhs.owner == time_op_1
        assert duration.lhs.owner == max_op

    def test_function_with_two_time_arguments_resolves_as_expected(self):
        """Tests a function with two time arguments.

        Tests with a variable time on both frames, followed by a synchronization, followed
        by constant times on both frames, and a second synchronization. We expect the first
        synchronization to resolve to waits with a maximum over the two variable times, and
        the second synchronization to resolve waits that only depend on the constants.
        """

        module, arguments, builder = build_module_with_arguments(TimeType(), TimeType())
        time_arg_1, time_arg_2 = arguments
        ops, frames = _make_block_with_frames(2)

        amp_op = ConstantOp(AmplitudeAttr(1.0))
        waveform_op_1 = SquareWaveformOp(time_arg_1, amp_op.result)
        pulse_op_1 = PulseOp(frames[0], waveform_op_1.result)
        waveform_op_2 = SquareWaveformOp(time_arg_2, amp_op.result)
        pulse_op_2 = PulseOp(frames[1], waveform_op_2.result)
        sync_op_1 = SynchronizeOp(pulse_op_1.result, pulse_op_2.result)
        time_op_1 = ConstantOp(TimeAttr(64_000))
        time_op_2 = ConstantOp(TimeAttr(128_000))
        waveform_op_3 = SquareWaveformOp(time_op_1.result, amp_op.result)
        waveform_op_4 = SquareWaveformOp(time_op_2.result, amp_op.result)
        pulse_op_3 = PulseOp(sync_op_1.result[0], waveform_op_3.result)
        pulse_op_4 = PulseOp(sync_op_1.result[1], waveform_op_4.result)
        sync_op_2 = SynchronizeOp(pulse_op_3.result, pulse_op_4.result)

        ops += [
            amp_op,
            waveform_op_1,
            pulse_op_1,
            waveform_op_2,
            pulse_op_2,
            sync_op_1,
            time_op_1,
            time_op_2,
            waveform_op_3,
            waveform_op_4,
            pulse_op_3,
            pulse_op_4,
            sync_op_2,
        ]
        for op in ops:
            builder.insert(op)

        TimelineNormalization().apply(_CONTEXT, module)

        # Check synchronises are resolved
        ops = _get_ops_of_types(module, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 4

        # Check the lineage of the first frame
        lineage_0 = _track_lineage_of_frame(frames[0])
        assert len(lineage_0) == 4
        assert lineage_0[0] is pulse_op_1
        assert isinstance(lineage_0[1], WaitOp)
        duration = lineage_0[1].duration.owner
        assert isinstance(duration, SubOp)
        assert duration.rhs == time_arg_1
        assert isinstance(duration.lhs.owner, MaxTimeOp)
        max_op1 = duration.lhs.owner
        assert len(max_op1.times) == 2
        assert {time_arg_1, time_arg_2} == set(max_op1.times)
        assert lineage_0[2] is pulse_op_3
        assert isinstance(lineage_0[3], WaitOp)
        duration = lineage_0[3].duration.owner
        assert isinstance(duration, SubOp)
        assert duration.rhs.owner == time_op_1
        assert isinstance(duration.lhs.owner, MaxTimeOp)
        max_op2 = duration.lhs.owner
        assert len(max_op2.times) == 2
        assert {time_op_1, time_op_2} == {time.owner for time in max_op2.times}

        # Check the lineage of the second frame
        lineage_1 = _track_lineage_of_frame(frames[1])
        assert len(lineage_1) == 4
        assert lineage_1[0] is pulse_op_2
        assert isinstance(lineage_1[1], WaitOp)
        duration = lineage_1[1].duration.owner
        assert isinstance(duration, SubOp)
        assert duration.rhs == time_arg_2
        assert duration.lhs.owner == max_op1
        assert lineage_1[2] is pulse_op_4
        assert isinstance(lineage_1[3], WaitOp)
        duration = lineage_1[3].duration.owner
        assert isinstance(duration, SubOp)
        assert duration.rhs.owner == time_op_2
        assert duration.lhs.owner == max_op2

    def test_loop_with_time_argument_resolves_as_expected(self):
        """Tests a loop with a time argument.

        Does the same one argument test as the function case, but with a loop instead
        providing the variable instead.
        """

        lower_bound = ArithConstantOp(IntegerAttr(0, i32))
        upper_bound = ArithConstantOp(IntegerAttr(10, i32))
        step = ArithConstantOp(IntegerAttr(1, i32))
        time_start = ConstantOp(TimeAttr(64_000))
        time_increment = ConstantOp(TimeAttr(8_000))
        for_body = Block([], arg_types=(i32, TimeType()))

        time_arg = for_body.args[1]

        ops, frames = _make_block_with_frames(2)

        time_arg = AddOp(time_arg, time_increment.result, TimeType())
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        waveform_op_1 = SquareWaveformOp(time_arg, amp_op.result)
        pulse_op = PulseOp(frames[0], waveform_op_1.result)
        sync_op_1 = SynchronizeOp(frames[1], pulse_op.result)
        time_op_1 = ConstantOp(TimeAttr(64_000))
        time_op_2 = ConstantOp(TimeAttr(128_000))
        waveform_op_2 = SquareWaveformOp(time_op_1.result, amp_op.result)
        waveform_op_3 = SquareWaveformOp(time_op_2.result, amp_op.result)
        pulse_op_2 = PulseOp(sync_op_1.result[0], waveform_op_2.result)
        pulse_op_3 = PulseOp(sync_op_1.result[1], waveform_op_3.result)
        sync_op_2 = SynchronizeOp(pulse_op_2.result, pulse_op_3.result)
        yield_op = YieldOp(time_arg)

        ops = ops + [
            time_arg,
            amp_op,
            waveform_op_1,
            pulse_op,
            sync_op_1,
            time_op_1,
            time_op_2,
            waveform_op_2,
            waveform_op_3,
            pulse_op_2,
            pulse_op_3,
            sync_op_2,
            yield_op,
        ]

        for op in ops:
            for_body.add_op(op)

        for_loop = ForOp(
            lb=lower_bound.result,
            ub=upper_bound.result,
            step=step.result,
            iter_args=[time_start.result],
            body=for_body,
        )

        module = build_module_from_ops(
            [lower_bound, upper_bound, step, time_start, time_increment, for_loop]
        )

        TimelineNormalization().apply(_CONTEXT, module)

        # Check synchronises are resolved
        ops = _get_ops_of_types(module, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 3

        # Check the lineage of the first frame
        lineage_0 = _track_lineage_of_frame(frames[0])
        assert len(lineage_0) == 3
        assert lineage_0[0] is pulse_op
        assert lineage_0[1] is pulse_op_3
        assert isinstance(lineage_0[2], WaitOp)
        duration = lineage_0[2].duration.owner
        assert isinstance(duration, SubOp)
        assert duration.rhs.owner == time_op_2
        assert isinstance(duration.lhs.owner, MaxTimeOp)
        max_op = duration.lhs.owner
        assert len(max_op.times) == 2
        assert {time_op_1.result, time_op_2.result} == set(max_op.times)

        # Check the lineage of the second frame
        lineage_1 = _track_lineage_of_frame(frames[1])
        assert len(lineage_1) == 3
        assert isinstance(lineage_1[0], WaitOp)
        assert lineage_1[0].duration == time_arg.result
        assert lineage_1[0].frame == frames[1]
        assert lineage_1[1] is pulse_op_2
        assert isinstance(lineage_1[2], WaitOp)
        duration = lineage_1[2].duration.owner
        assert isinstance(duration, SubOp)
        assert duration.rhs.owner == time_op_1
        assert duration.lhs.owner == max_op


class TestTimelineNormalizationWithUnknowns:
    """Tests with operations that have unknown timing semantics.

    Checks when timing is unknown, synchronization is left in tact, whether that be because
    of unknown frame consumers or nested operations.
    """

    @irdl_op_definition
    class _UnknownFrameConsumerOp(IRDLOperation):
        """An operation that consumes a frame, but has unknown timing semantics."""

        name = "unknown_frame_consumer"

        frames = var_operand_def(FrameType)
        result = var_result_def(FrameType)

        def __init__(self, *frames: SSAValue | Operation):
            """
            :param frames: A variable number of SSA values representing the frames to be
                synchronized.
            """
            frame_types = [SSAValue.get(frame, type=FrameType).type for frame in frames]
            return super().__init__(operands=[frames], result_types=[frame_types])

    @irdl_op_definition
    class _UnknownRegionOp(IRDLOperation):
        """An operation that has a region, but unknown timing semantics."""

        name = "unknown_region"

        body = region_def("single_block")

        def __init__(self):
            return super().__init__(regions=[Region()])

    def test_unknown_frame_consumer_leaves_time_as_unknown(self):
        """Tests that if we have an an operation that consumes frames with unspecified
        scheduling semantics, then the frames subsequent timings are treated as unknown, and
        synchronizations are not resolved.

        Adds two synchronizations to test the second one can be resolved, given the context
        of the first.
        """

        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op = PulseOp(frames[0], square_op.result)
        unknown_op = self._UnknownFrameConsumerOp(pulse_op.result, frames[1])
        sync_op_1 = SynchronizeOp(*unknown_op.result)
        time_op_2 = ConstantOp(TimeAttr(128_000))
        square_op_2 = SquareWaveformOp(time_op_2.result, amp_op.result)
        pulse_op_2 = PulseOp(sync_op_1.result[0], square_op_2.result)
        sync_op_2 = SynchronizeOp(sync_op_1.result[1], pulse_op_2.result)
        module_op = build_module_from_ops(
            ops
            + [
                time_op,
                amp_op,
                square_op,
                pulse_op,
                unknown_op,
                sync_op_1,
                time_op_2,
                square_op_2,
                pulse_op_2,
                sync_op_2,
            ]
        )

        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check only one synchronize is resolved, and there's one wait
        ops = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 1
        assert len(ops[WaitOp]) == 1
        wait_op = ops[WaitOp][0]

        # Make sure lineages are as expected
        lineage_0 = _track_lineage_of_frame(frames[0])
        assert len(lineage_0) == 4
        assert lineage_0[0] is pulse_op
        assert lineage_0[1] is unknown_op
        assert lineage_0[2] is sync_op_1
        assert lineage_0[3] is pulse_op_2

        lineage = _track_lineage_of_frame(frames[1])
        assert len(lineage) == 3
        assert lineage[0] is unknown_op
        assert lineage[1] is sync_op_1
        assert lineage[2] is wait_op
        assert wait_op.duration.owner == time_op_2

    def test_unknown_frame_consumer_does_not_invalidate_other_frames(self):
        """Does the same test as the previous, but with a third and fourth frame that are
        then synchronized together, to check that the unknown frame consumer doesn't
        invalidate other frames."""

        ops, frames = _make_block_with_frames(4)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op = PulseOp(frames[0], square_op.result)
        pulse_op_2 = PulseOp(frames[2], square_op.result)
        unknown_op = self._UnknownFrameConsumerOp(pulse_op.result, frames[1])
        sync_op_1 = SynchronizeOp(pulse_op_2.result, frames[3])
        module_op = build_module_from_ops(
            ops
            + [
                time_op,
                amp_op,
                square_op,
                pulse_op,
                pulse_op_2,
                unknown_op,
                sync_op_1,
            ]
        )

        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check the synchronize is resolved, and there is one wait op
        ops = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 0
        assert len(ops[WaitOp]) == 1
        wait_op = ops[WaitOp][0]
        assert wait_op.duration.owner is time_op

    def test_unknown_frame_consumer_with_synchronize_between_affected_and_unaffected(self):
        """Tests an unknown frame consumer followed by a synchronize that synchronizes the
        affected frame with an unaffected frame, to check that the synchronize is left in
        tact."""

        ops, frames = _make_block_with_frames(3)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op = PulseOp(frames[0], square_op.result)
        unknown_op = self._UnknownFrameConsumerOp(pulse_op.result, frames[1])
        sync_op_1 = SynchronizeOp(unknown_op.result[0], frames[2])
        module_op = build_module_from_ops(
            ops
            + [
                time_op,
                amp_op,
                square_op,
                pulse_op,
                unknown_op,
                sync_op_1,
            ]
        )

        _, module_op_clone = TimelineNormalization().apply_to_clone(_CONTEXT, module_op)

        assert module_op.is_structurally_equivalent(module_op_clone)

    def test_unknown_region_leaves_synchronization_unresolved(self):
        """Tests that if we have an an operation with a region with unspecified scheduling
        semantics, then the frames within that region have unknown timings, and
        synchronizations are not resolved."""

        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op = PulseOp(frames[0], square_op.result)
        unknown_region_op = self._UnknownRegionOp()
        sync_op_1 = SynchronizeOp(frames[1], pulse_op.result)
        time_op_2 = ConstantOp(TimeAttr(128_000))
        square_op_2 = SquareWaveformOp(time_op_2.result, amp_op.result)
        pulse_op_2 = PulseOp(sync_op_1.result[0], square_op_2.result)
        sync_op_2 = SynchronizeOp(sync_op_1.result[1], pulse_op_2.result)
        module_op = build_module_from_ops(
            ops
            + [
                time_op,
                amp_op,
                square_op,
                pulse_op,
                unknown_region_op,
                sync_op_1,
                time_op_2,
                square_op_2,
                pulse_op_2,
                sync_op_2,
            ]
        )

        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check no synchronizes are resolved, and there are no waits
        ops = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 1
        assert len(ops[WaitOp]) == 1

        # Check the wait is on the correct frame, and has the correct duration
        wait_op = ops[WaitOp][0]
        assert wait_op.frame == sync_op_1.result[1]
        assert wait_op.duration.owner == time_op_2

    def test_ops_within_region_cant_be_immediately_resolved(self):
        """Creates IR with a ForLoop interweaved, and checks the first synchronization
        within can't be resolved."""

        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        pulse_op = PulseOp(frames[0], square_op.result)

        # Create a for loop  which acts on the two frames
        for_body = Block(arg_types=[i32, pulse_op.result.type, frames[1].type])
        lb = ArithConstantOp(IntegerAttr(0, i32))
        ub = ArithConstantOp(IntegerAttr(10, i32))
        step = ArithConstantOp(IntegerAttr(1, i32))
        for_loop = ForOp(
            lb=lb.result,
            ub=ub.result,
            step=step.result,
            iter_args=[pulse_op.result, frames[1]],
            body=for_body,
        )

        # Add pulse ops
        sync_op_1 = SynchronizeOp(for_body.args[1], for_body.args[2])
        for_body.add_op(sync_op_1)
        pulse_op_2 = PulseOp(sync_op_1.result[0], square_op.result)
        for_body.add_op(pulse_op_2)
        sync_op_2 = SynchronizeOp(sync_op_1.result[1], pulse_op_2.result)
        for_body.add_op(sync_op_2)
        module_op = build_module_from_ops(
            ops
            + [
                time_op,
                amp_op,
                square_op,
                pulse_op,
                for_loop,
            ]
        )

        TimelineNormalization().apply(_CONTEXT, module_op)

        # Find the synchronizations and waits
        ops = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 1
        assert len(ops[WaitOp]) == 1

        # Check the wait op has the correct properties
        wait_op = ops[WaitOp][0]
        assert wait_op.frame == sync_op_1.result[1]
        assert wait_op.duration.owner == time_op

    def test_unknown_pulse_timing_invalidates_frame(self):
        """Tests that if the source of a pulse isn't known, then the frame it acts on is
        treated as having unknown timing, and synchronizations aren't resolved.

        Tests by adding two waveforms together.
        """

        ops, frames = _make_block_with_frames(4)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        square_op_2 = SquareWaveformOp(time_op.result, amp_op.result)
        waveform_op = AddOp(square_op.result, square_op_2.result, WaveformType())
        pulse_op_1 = PulseOp(frames[0], waveform_op.result)
        pulse_op_2 = PulseOp(frames[3], square_op.result)

        sync_op_1 = SynchronizeOp(frames[1], pulse_op_1.result)
        sync_op_2 = SynchronizeOp(frames[2], pulse_op_2.result)
        module_op = build_module_from_ops(
            ops
            + [
                time_op,
                amp_op,
                square_op,
                square_op_2,
                waveform_op,
                pulse_op_1,
                pulse_op_2,
                sync_op_1,
                sync_op_2,
            ]
        )

        TimelineNormalization().apply(_CONTEXT, module_op)

        # Check only one synchronize is resolved, and on the right frames
        ops = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp])
        assert len(ops[SynchronizeOp]) == 1
        assert ops[SynchronizeOp][0] is sync_op_1
        assert len(ops[WaitOp]) == 1
        wait_op = ops[WaitOp][0]
        assert wait_op.frame == frames[2]
        assert wait_op.duration.owner == time_op


_READOUT_LANES = pytest.mark.parametrize(
    "pulse_width, delay, acquire_duration, longest_lane",
    [
        (1_600_000, 240_000, 1_000_000, 1_600_000),
        (800_000, 240_000, 1_360_000, 1_600_000),
        (800_000, 240_000, 400_000, 800_000),
    ],
    ids=["pulse-lane-longest", "acquire-lane-longest", "shorter-region"],
)


# Lane layouts as (number of lanes, [(lane, wait duration), ...] in block order), with the
# longest lane's duration.
_LANE_LAYOUTS = pytest.mark.parametrize(
    "num_lanes, waits, longest_lane",
    [
        (2, [(0, 1_000), (1, 300), (0, 400), (1, 500)], 1_400),
        (2, [(0, 700)], 700),
        (1, [(0, 300), (0, 400)], 700),
        (2, [], 0),
    ],
    ids=["interleaved-lanes", "empty-lane", "one-lane", "all-lanes-empty"],
)


def _readout_ops(
    frame: SSAValue, pulse_width: int, delay: int, acquire_duration: int
) -> tuple[list[Operation], ParallelOp]:
    """Builds the constants, waveform and read-out region on a frame."""

    width_op = ConstantOp(TimeAttr(pulse_width))
    amp_op = ConstantOp(AmplitudeAttr(0.5))
    square_op = SquareWaveformOp(width_op.result, amp_op.result)
    delay_op = ConstantOp(TimeAttr(delay))
    duration_op = ConstantOp(TimeAttr(acquire_duration))
    parallel = build_readout_region(
        frame, square_op.result, delay_op.result, duration_op.result, False
    )
    return [width_op, amp_op, square_op, delay_op, duration_op, parallel], parallel


def _constant_time(value: SSAValue) -> int:
    """Returns the time held by a constant op's result."""

    assert isinstance(value.owner, ConstantOp)
    return value.owner.value.value.data


def _lane_lengths(parallel: ParallelOp) -> list[int]:
    """Returns how long each lane of a region lasts, adding up the constant durations of the
    ops along it."""

    lengths = []
    for lane in parallel.lanes:
        length = 0
        for op in _track_lineage_of_frame(lane):
            if isinstance(op, PulseOp):
                length += _constant_time(op.waveform.owner.width)
            elif isinstance(op, AcquireOp | WaitOp):
                length += _constant_time(op.duration)
        lengths.append(length)
    return lengths


class TestTimelineNormalizationWithParallelRegion:
    """Tests that a ``pulse.parallel`` region advances its frame by its longest lane, pads
    its other lanes to that length, and leaves other frames alone."""

    @_READOUT_LANES
    def test_sync_after_region_waits_for_longest_lane(
        self, pulse_width, delay, acquire_duration, longest_lane
    ):
        """A sync between the region's frame and an idle frame resolves to a wait on the
        idle frame that lasts as long as the longest lane."""

        ops, frames = _make_block_with_frames(2)
        readout_ops, parallel = _readout_ops(
            frames[0], pulse_width, delay, acquire_duration
        )
        sync_op = SynchronizeOp(parallel.frame_result, frames[1])
        module_op = build_module_from_ops(ops + readout_ops + [sync_op, ReturnOp()])

        TimelineNormalization().apply(_CONTEXT, module_op)
        CanonicalizePass().apply(_CONTEXT, module_op)
        module_op.verify()

        assert not _get_ops_of_types(module_op, SynchronizeOp)[SynchronizeOp]
        [wait_op] = [
            op
            for op in _get_ops_of_types(module_op, WaitOp)[WaitOp]
            if op.parent_op() is not parallel
        ]
        assert wait_op.frame == frames[1]
        assert _constant_time(wait_op.duration) == longest_lane

    @_READOUT_LANES
    def test_parent_advances_by_longest_lane(
        self, pulse_width, delay, acquire_duration, longest_lane
    ):
        """When the other frame is busy for longer, the region's frame waits for the
        difference, so its own time after the region is the longest lane."""

        other_time = 2_400_000
        ops, frames = _make_block_with_frames(2)
        readout_ops, parallel = _readout_ops(
            frames[0], pulse_width, delay, acquire_duration
        )
        other_wait_time = ConstantOp(TimeAttr(other_time))
        other_wait = WaitOp(frames[1], other_wait_time.result)
        sync_op = SynchronizeOp(parallel.frame_result, other_wait.result)
        module_op = build_module_from_ops(
            ops + readout_ops + [other_wait_time, other_wait, sync_op, ReturnOp()]
        )

        TimelineNormalization().apply(_CONTEXT, module_op)
        CanonicalizePass().apply(_CONTEXT, module_op)
        module_op.verify()

        [wait_op] = [
            op
            for op in _get_ops_of_types(module_op, WaitOp)[WaitOp]
            if op.frame == parallel.frame_result
        ]
        assert _constant_time(wait_op.duration) == other_time - longest_lane

    def test_parent_keeps_its_time_domain(self):
        """Frames from block arguments share a domain only after a sync.

        A region on one of them keeps that domain, so a later sync between them still
        resolves.
        """

        module_op, (frame_0, frame_1), builder = build_module_with_arguments(
            FrameType("port0"), FrameType("port1")
        )
        first_sync = builder.insert(SynchronizeOp(frame_0, frame_1))
        readout_ops, parallel = _readout_ops(
            first_sync.results[0], 1_600_000, 240_000, 1_000_000
        )
        for op in readout_ops:
            builder.insert(op)
        builder.insert(SynchronizeOp(parallel.frame_result, first_sync.results[1]))
        builder.insert(ReturnOp())

        TimelineNormalization().apply(_CONTEXT, module_op)
        CanonicalizePass().apply(_CONTEXT, module_op)
        module_op.verify()

        assert _get_ops_of_types(module_op, SynchronizeOp)[SynchronizeOp] == [first_sync]
        waits = [
            op
            for op in _get_ops_of_types(module_op, WaitOp)[WaitOp]
            if op.frame == first_sync.results[1]
        ]
        assert len(waits) == 1
        assert _constant_time(waits[0].duration) == 1_600_000

    def test_region_does_not_stop_syncs_between_other_frames(self):
        """A region on one frame leaves the timing of other frames known, so a sync between
        them after the region resolves."""

        ops, frames = _make_block_with_frames(3)
        time_op = ConstantOp(TimeAttr(64_000))
        wait_op = WaitOp(frames[1], time_op.result)
        readout_ops, _ = _readout_ops(frames[2], 1_600_000, 240_000, 1_000_000)
        sync_op = SynchronizeOp(frames[0], wait_op.result)
        module_op = build_module_from_ops(
            ops + [time_op, wait_op] + readout_ops + [sync_op, ReturnOp()]
        )

        TimelineNormalization().apply(_CONTEXT, module_op)
        module_op.verify()

        assert not _get_ops_of_types(module_op, SynchronizeOp)[SynchronizeOp]
        [new_wait] = [
            op
            for op in _get_ops_of_types(module_op, WaitOp)[WaitOp]
            if op.frame == frames[0]
        ]
        assert new_wait.duration == time_op.result

    def test_unknown_pulse_length_in_region_leaves_sync_unresolved(self):
        """A pulse of unknown length in a lane makes the frame's time unknown after the
        region, as it does outside one."""

        ops, frames = _make_block_with_frames(2)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        square_op_2 = SquareWaveformOp(time_op.result, amp_op.result)
        waveform_op = AddOp(square_op.result, square_op_2.result, WaveformType())
        parallel = build_readout_region(
            frames[0], waveform_op.result, time_op.result, time_op.result, False
        )
        sync_op = SynchronizeOp(parallel.frame_result, frames[1])
        module_op = build_module_from_ops(
            ops
            + [time_op, amp_op, square_op, square_op_2, waveform_op, parallel]
            + [sync_op, ReturnOp()]
        )

        TimelineNormalization().apply(_CONTEXT, module_op)

        assert _get_ops_of_types(module_op, SynchronizeOp)[SynchronizeOp] == [sync_op]

    @_LANE_LAYOUTS
    def test_lane_layouts_advance_by_longest_lane(self, num_lanes, waits, longest_lane):
        """Lanes whose ops interleave in block order, empty lanes and a single lane all
        advance the frame by the longest lane."""

        ops, frames = _make_block_with_frames(2)
        region_ops, parallel = build_wait_region(frames[0], num_lanes, waits)
        sync_op = SynchronizeOp(parallel.frame_result, frames[1])
        module_op = build_module_from_ops(ops + region_ops + [sync_op, ReturnOp()])

        TimelineNormalization().apply(_CONTEXT, module_op)
        CanonicalizePass().apply(_CONTEXT, module_op)
        module_op.verify()

        assert not _get_ops_of_types(module_op, SynchronizeOp)[SynchronizeOp]
        other_waits = [
            op
            for op in _get_ops_of_types(module_op, WaitOp)[WaitOp]
            if op.frame == frames[1]
        ]
        assert [_constant_time(op.duration) for op in other_waits] == (
            [longest_lane] if longest_lane else []
        )

    @_READOUT_LANES
    def test_readout_lanes_are_padded_to_longest_lane(
        self, pulse_width, delay, acquire_duration, longest_lane
    ):
        """The shorter lane of a read-out region waits at its end, so both lanes last as
        long as the longest lane."""

        ops, frames = _make_block_with_frames(1)
        readout_ops, parallel = _readout_ops(
            frames[0], pulse_width, delay, acquire_duration
        )
        module_op = build_module_from_ops(ops + readout_ops + [ReturnOp()])

        TimelineNormalization().apply(_CONTEXT, module_op)
        CanonicalizePass().apply(_CONTEXT, module_op)
        module_op.verify()

        assert _lane_lengths(parallel) == [longest_lane, longest_lane]
        assert parallel.body.block.last_op.name == "pulse.yield"

    @_LANE_LAYOUTS
    def test_lane_layouts_are_padded_to_longest_lane(self, num_lanes, waits, longest_lane):
        """Interleaved lanes, empty lanes and a single lane are all padded to the longest
        lane, and lanes that are already that long get no wait."""

        ops, frames = _make_block_with_frames(1)
        region_ops, parallel = build_wait_region(frames[0], num_lanes, waits)
        module_op = build_module_from_ops(ops + region_ops + [ReturnOp()])
        lengths_before = [
            sum(duration for lane, duration in waits if lane == i) for i in range(num_lanes)
        ]
        num_padded = sum(length < longest_lane for length in lengths_before)

        TimelineNormalization().apply(_CONTEXT, module_op)
        CanonicalizePass().apply(_CONTEXT, module_op)
        module_op.verify()

        assert _lane_lengths(parallel) == [longest_lane] * num_lanes
        num_waits = len(_get_ops_of_types(parallel, WaitOp)[WaitOp])
        assert num_waits == len(waits) + num_padded

    def test_unknown_pulse_length_in_region_does_not_pad_lanes(self):
        """A pulse of unknown length means the longest lane is unknown, so no lane is
        padded."""

        ops, frames = _make_block_with_frames(1)
        time_op = ConstantOp(TimeAttr(64_000))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        square_op_2 = SquareWaveformOp(time_op.result, amp_op.result)
        waveform_op = AddOp(square_op.result, square_op_2.result, WaveformType())
        parallel = build_readout_region(
            frames[0], waveform_op.result, time_op.result, time_op.result, False
        )
        region_ops = list(parallel.body.block.ops)
        module_op = build_module_from_ops(
            ops
            + [time_op, amp_op, square_op, square_op_2, waveform_op, parallel]
            + [ReturnOp()]
        )

        TimelineNormalization().apply(_CONTEXT, module_op)

        assert list(parallel.body.block.ops) == region_ops

    def test_time_expressions_are_built_before_region(self):
        """The additions, maximum and padding times over the lanes go before the region,
        which may only hold pulses, acquisitions and waits, so the program still
        verifies."""

        ops, frames = _make_block_with_frames(2)
        readout_ops, parallel = _readout_ops(frames[0], 1_600_000, 240_000, 1_000_000)
        sync_op = SynchronizeOp(parallel.frame_result, frames[1])
        module_op = build_module_from_ops(ops + readout_ops + [sync_op, ReturnOp()])

        TimelineNormalization().apply(_CONTEXT, module_op)
        module_op.verify()

        expressions = _get_ops_of_types(module_op, [AddOp, MaxTimeOp, SubOp])
        assert expressions[AddOp]
        assert expressions[MaxTimeOp]
        assert expressions[SubOp]
        for op in expressions[AddOp] + expressions[MaxTimeOp] + expressions[SubOp]:
            assert op.parent_block() is parallel.parent_block()
            assert op.is_before_in_block(parallel)


class TestErrors:
    """Tests errors are raised for unsupported situations."""

    def test_multiple_blocks_in_region_raises_error(self):
        """Tests that if we have a region with multiple blocks, then we raise an error."""

        block_1 = Block([])
        block_2 = Block([])
        region = Region([block_1, block_2])
        module_op = ModuleOp(ops=region)

        with pytest.raises(NotImplementedError, match="multiple blocks"):
            TimelineNormalization().apply(_CONTEXT, module_op)


class TestTimelineNormalizationScaling:
    """Tests the pass copes with programs that contain very many synchronizations."""

    def test_long_chain_of_synchronizes_is_resolved_without_recursion_error(self):
        """Creates a program that repeatedly pulses one frame and synchronizes it with a
        second frame, and finally synchronizes both with a third, idle frame.

        Every synchronize rebases the first two frames onto an expression one level deeper
        than the last. The final synchronize needs that whole expression, so the pass has to
        hash, compare and materialize it without exceeding Python's recursion limit.
        """

        num_syncs = 5000
        width = 64_000

        ops, frames = _make_block_with_frames(3)
        time_op = ConstantOp(TimeAttr(width))
        amp_op = ConstantOp(AmplitudeAttr(1.0))
        square_op = SquareWaveformOp(time_op.result, amp_op.result)
        ops.extend([time_op, amp_op, square_op])

        frame_0, frame_1 = frames[0], frames[1]
        for _ in range(num_syncs):
            pulse_op = PulseOp(frame_0, square_op.result)
            sync_op = SynchronizeOp(pulse_op.result, frame_1)
            ops.extend([pulse_op, sync_op])
            frame_0, frame_1 = sync_op.results
        ops.append(SynchronizeOp(frame_0, frame_1, frames[2]))

        module_op = build_module_from_ops(ops)
        TimelineNormalization().apply(_CONTEXT, module_op)

        ops_by_type = _get_ops_of_types(module_op, [SynchronizeOp, WaitOp])
        assert len(ops_by_type[SynchronizeOp]) == 0

        # The second frame waits for one pulse after every pulse, and at the end the third
        # frame waits for the full duration of all the pulses.
        wait_ops = ops_by_type[WaitOp]
        assert len(wait_ops) == num_syncs + 1
        CanonicalizePass().apply(_CONTEXT, module_op)
        assert wait_ops[-1].frame == frames[2]
        for wait_op in wait_ops[:-1]:
            assert wait_op.duration.owner.value.value.data == width
        assert wait_ops[-1].duration.owner.value.value.data == num_syncs * width

    def test_long_equal_lanes_are_normalized_without_recursion_error(self):
        """Two lanes of many waits that share one duration build equal expressions that
        share no objects, so comparing them walks every level.

        The comparison must not exceed Python's recursion limit.
        """

        num_waits = 5000

        ops, frames = _make_block_with_frames(2)
        duration = ConstantOp(TimeAttr(100))
        parallel = ParallelOp(frames[0], 2)
        lanes = list(parallel.lanes)
        for _ in range(num_waits):
            for index, lane in enumerate(lanes):
                wait = WaitOp(lane, duration.result)
                parallel.body.block.add_op(wait)
                lanes[index] = wait.result
        parallel.body.block.add_op(PulseYieldOp())
        sync_op = SynchronizeOp(parallel.frame_result, frames[1])
        module_op = build_module_from_ops(ops + [duration, parallel, sync_op, ReturnOp()])

        TimelineNormalization().apply(_CONTEXT, module_op)

        assert not _get_ops_of_types(module_op, SynchronizeOp)[SynchronizeOp]
        assert len(_get_ops_of_types(parallel, WaitOp)[WaitOp]) == 2 * num_waits


def _with_hash(expression: _TimeExpression, value: int) -> _TimeExpression:
    """Force an expression's cached hash, to reach the comparison that runs on a hash
    collision."""
    object.__setattr__(expression, "_hash", value)
    return expression


class TestTimeExpressionEquality:
    """Tests that time expressions compare by structure, at any depth."""

    @pytest.fixture
    def values(self) -> list[SSAValue]:
        return [ConstantOp(TimeAttr(time)).result for time in (100, 200)]

    @pytest.fixture
    def point(self) -> InsertPoint:
        return InsertPoint.at_end(Block())

    @staticmethod
    def _chain(value: SSAValue, depth: int, point: InsertPoint) -> _TimeExpression:
        expression = value
        for _ in range(depth):
            expression = _TimeExpression.add(expression, value, point)
        return expression

    def test_deep_equal_expressions_are_equal(self, values, point):
        """Equal expressions that share no objects compare equal at any depth."""

        assert self._chain(values[0], 5000, point) == self._chain(values[0], 5000, point)

    def test_deep_expressions_differing_at_the_bottom_are_not_equal(self, values, point):
        """Expressions that differ only in their deepest operand are not equal.

        The hashes above it are forced equal, so the comparison walks down to it.
        """

        left = _TimeExpression.add(values[0], values[0], point)
        right = _TimeExpression.add(values[0], values[1], point)
        for _ in range(5000):
            left = _with_hash(_TimeExpression.add(left, values[0], point), 0)
            right = _with_hash(_TimeExpression.add(right, values[0], point), 0)

        assert left != right

    @pytest.mark.parametrize(
        "kind", ["other-operand", "expression-for-value", "other-operation", "other-point"]
    )
    def test_colliding_hashes_with_different_structure_are_not_equal(
        self, kind, values, point
    ):
        """Expressions with the same hash but a different structure are not equal."""

        left = _TimeExpression.add(values[0], values[0], point)
        if kind == "other-operand":
            right = _TimeExpression.add(values[0], values[1], point)
        elif kind == "expression-for-value":
            right = _TimeExpression.add(
                values[0], _TimeExpression.constant(TimeAttr(100), point), point
            )
        elif kind == "other-operation":
            right = _TimeExpression.max(values[0], values[1], insertion_point=point)
            left = _TimeExpression(left.operation_type, right.operands, point)
        else:
            right = _TimeExpression.add(values[0], values[0], InsertPoint.at_end(Block()))

        assert _with_hash(left, 0) != _with_hash(right, 0)

    def test_expression_is_not_equal_to_a_value(self, values, point):
        """An expression is never equal to an SSA value."""

        assert _TimeExpression.add(values[0], values[0], point) != values[0]

    def test_constants_with_separate_equal_attributes_are_equal(self, point):
        """Constants compare their attributes by value, not identity."""

        left = _TimeExpression.constant(TimeAttr(100), point)
        right = _TimeExpression.constant(TimeAttr(100), point)

        assert left.operands[0] is not right.operands[0]
        assert left == right
