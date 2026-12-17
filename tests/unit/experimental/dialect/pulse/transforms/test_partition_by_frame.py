# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

from dataclasses import dataclass

import pytest
from xdsl.context import Context
from xdsl.dialects import func
from xdsl.dialects.arith import ConstantOp as ArithConstantOp
from xdsl.dialects.builtin import IndexType, ModuleOp, StringAttr
from xdsl.interpreters.scf import scf
from xdsl.ir import Block, Region
from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, region_def, result_def
from xdsl.utils.exceptions import PassFailedException

from qat.experimental.dialect.pulse.ir import (
    AcquireOp,
    AmplitudeAttr,
    ConstantOp,
    CreateFrameOp,
    FrameType,
    FrequencyAttr,
    ParallelOp,
    PulseOp,
    SquareWaveformOp,
    SynchronizeOp,
    TimeAttr,
    WaitOp,
    YieldOp,
)
from qat.experimental.dialect.pulse.transforms.partition_by_frame import (
    FrameLineage,
    FrameLineageAnalysis,
    FrameLineagePass,
    FrameNode,
    build_frame_lineage_analysis,
)


def _module_with_main(ops):
    return ModuleOp([func.FuncOp("main", ((), ()), Region(Block(ops)))])


@irdl_op_definition
class _FrameSideEffectOp(IRDLOperation):
    name = "test.frame_side_effect"
    frame = operand_def(FrameType)

    def __init__(self, frame):
        super().__init__(operands=[frame])


@irdl_op_definition
class _AmbiguousMergeOp(IRDLOperation):
    name = "test.ambiguous_merge"
    lhs = operand_def(FrameType)
    rhs = operand_def(FrameType)
    result = result_def(FrameType)

    def __init__(self, lhs, rhs):
        lhs_type = lhs.result.type if isinstance(lhs, CreateFrameOp) else lhs.type
        super().__init__(operands=[lhs, rhs], result_types=[lhs_type])


@irdl_op_definition
class _RegionBearingOp(IRDLOperation):
    name = "test.region_bearing"
    body = region_def()

    def __init__(self, body: Region):
        super().__init__(regions=[body])


@dataclass
class _Readout:
    """A read-out built by :func:`_readout`, with the ops each test checks."""

    ops: list
    parallel: ParallelOp
    pulse: PulseOp
    wait: WaitOp
    acquire: AcquireOp
    after: WaitOp


def _readout(frame):
    """Build a read-out on ``frame``: a two-lane ``pulse.parallel`` then a ``pulse.wait``.

    Lane 0 plays a pulse; lane 1 waits, acquires and yields the acquisition.
    """
    amp = ConstantOp(AmplitudeAttr(0.3))
    width = ConstantOp(TimeAttr(40e3))
    waveform = SquareWaveformOp(width, amp)
    duration = ConstantOp(TimeAttr(1e6))
    parallel = ParallelOp(frame, num_lanes=2, acquisitions=1)
    lane_0, lane_1 = parallel.lanes
    pulse = PulseOp(lane_0, waveform)
    wait = WaitOp(lane_1, duration)
    acquire = AcquireOp(wait.result, duration)
    parallel.body.block.add_ops([pulse, wait, acquire, YieldOp(acquire.acquisition_result)])
    after = WaitOp(parallel.frame_result, duration)
    return _Readout(
        ops=[amp, width, waveform, duration, parallel, after],
        parallel=parallel,
        pulse=pulse,
        wait=wait,
        acquire=acquire,
        after=after,
    )


def _shot_loop(ops):
    """Wrap ``ops`` in an ``scf.for``, as the importer does, and return the loop's ops."""
    zero = ArithConstantOp.from_int_and_width(0, IndexType())
    one = ArithConstantOp.from_int_and_width(1, IndexType())
    ten = ArithConstantOp.from_int_and_width(10, IndexType())
    body = Block([*ops, scf.YieldOp()], arg_types=[IndexType()])
    loop = scf.ForOp(zero, ten, one, [], body)
    return loop, [zero, one, ten, loop]


class TestFrameNode:
    def test_single_node_chain_contains_only_root(self):
        """Verify that a root node's chain yields exactly itself."""
        op = ConstantOp(FrequencyAttr(4.8e9))
        node = FrameNode(op=op, parent=None)
        assert list(node.chain()) == [node]

    def test_chain_walks_to_root_in_order(self):
        """Verify that chain() yields parent nodes in leaf-to-root order."""
        op0 = ConstantOp(FrequencyAttr(4.8e9))
        op1 = ConstantOp(FrequencyAttr(5.0e9))
        op2 = ConstantOp(FrequencyAttr(5.2e9))
        root = FrameNode(op=op0, parent=None)
        mid = FrameNode(op=op1, parent=root)
        leaf = FrameNode(op=op2, parent=mid)
        assert list(leaf.chain()) == [leaf, mid, root]

    def test_root_property_returns_ancestor_without_parent(self):
        """Verify that root property returns the top of the chain."""
        op0 = ConstantOp(FrequencyAttr(4.8e9))
        op1 = ConstantOp(FrequencyAttr(5.0e9))
        root = FrameNode(op=op0, parent=None)
        child = FrameNode(op=op1, parent=root)
        assert child.root is root
        assert root.root is root


class TestFrameLineage:
    def test_entry_ops_is_empty_when_related_ops_is_empty(self):
        """Verify that entry_ops is empty rather than raising when related_ops has not been
        seeded yet."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        lineage = FrameLineage(create_frame=frame, port="q0/drive")

        assert lineage.related_ops == []
        assert lineage.entry_ops == ()

    def test_add_node_without_an_enclosing_op_records_an_entry_block_op(self):
        """Verify that an operation added with no enclosing node is its own entry op."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        lineage = FrameLineage(create_frame=frame, port="q0/drive")

        lineage.add_node(frame)

        assert [n.op for n in lineage.related_ops] == [frame]
        assert lineage.related_ops[0].parent is None
        assert lineage.entry_ops == (frame,)

    def test_add_node_with_an_enclosing_op_records_the_enclosing_entry_op(self):
        """Verify that a nested operation reports its enclosing op as the entry op while
        remaining itself in related_ops."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        container = _RegionBearingOp(Region(Block([])))
        lineage = FrameLineage(create_frame=frame, port="q0/drive")

        lineage.add_node(frame, FrameNode(op=container, parent=None))

        assert [n.op for n in lineage.related_ops] == [frame]
        assert lineage.related_ops[0].parent.op is container
        assert lineage.entry_ops == (container,)


class TestFrameLineageAnalysis:
    def test_constructs_preassembled_lineages_with_derived_indexes(self):
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        lineage = FrameLineage(
            create_frame=frame,
            port="q0/drive",
            related_ops=[FrameNode(op=frame, parent=None)],
        )

        analysis = FrameLineageAnalysis.from_lineages([lineage])

        assert analysis.lineage_for_frame(frame.result) is lineage
        assert analysis.shared_ops == ()

    def test_partitions_by_frame_identity_not_port(self):
        """Verify that logical frame identity, not port identity, defines partitions."""
        freq_0 = ConstantOp(FrequencyAttr(4.8e9))
        freq_1 = ConstantOp(FrequencyAttr(5.2e9))
        frame_0 = CreateFrameOp(freq_0, StringAttr("q0/drive"))
        frame_1 = CreateFrameOp(freq_1, StringAttr("q0/drive"))

        time = ConstantOp(TimeAttr(16e3))
        wait_0 = WaitOp(frame_0, time)
        wait_1 = WaitOp(frame_1, time)
        stop = func.ReturnOp()
        analysis = build_frame_lineage_analysis(
            _module_with_main(
                [freq_0, freq_1, frame_0, frame_1, time, wait_0, wait_1, stop]
            )
        )

        assert [lin.frame for lin in analysis.lineages] == [frame_0.result, frame_1.result]
        assert analysis.lineage_for_frame(frame_0.result).port == "q0/drive"
        assert analysis.lineage_for_frame(frame_1.result).port == "q0/drive"
        assert analysis.port_counts == {"q0/drive": 2}
        assert [n.op for n in analysis.lineage_for_frame(frame_0.result).related_ops] == [
            frame_0,
            wait_0,
        ]
        assert [n.op for n in analysis.lineage_for_frame(frame_1.result).related_ops] == [
            frame_1,
            wait_1,
        ]

    def test_sync_is_attached_to_each_participating_frame(self):
        """Verify that a synchronize operation is recorded in each participating lineage."""
        freq_0 = ConstantOp(FrequencyAttr(4.8e9))
        freq_1 = ConstantOp(FrequencyAttr(6.0e9))
        frame_0 = CreateFrameOp(freq_0, StringAttr("q0/drive"))
        frame_1 = CreateFrameOp(freq_1, StringAttr("q1/drive"))
        sync = SynchronizeOp(frame_0, frame_1)
        duration = ConstantOp(TimeAttr(24e3))
        wait_0 = WaitOp(sync.results[0], duration)
        wait_1 = WaitOp(sync.results[1], duration)
        analysis = build_frame_lineage_analysis(
            _module_with_main(
                [
                    freq_0,
                    freq_1,
                    frame_0,
                    frame_1,
                    sync,
                    duration,
                    wait_0,
                    wait_1,
                    func.ReturnOp(),
                ]
            )
        )

        lin_0 = analysis.lineage_for_frame(frame_0.result)
        lin_1 = analysis.lineage_for_frame(frame_1.result)
        assert lin_0 is not None
        assert lin_1 is not None
        assert [n.op for n in lin_0.related_ops] == [
            frame_0,
            sync,
            wait_0,
        ]
        assert [n.op for n in lin_1.related_ops] == [
            frame_1,
            sync,
            wait_1,
        ]
        assert analysis.shared_ops == (sync,)

    def test_acquire_remains_in_same_partition(self):
        """Verify that acquisition and subsequent pulse use remain in one lineage."""
        freq = ConstantOp(FrequencyAttr(5.1e9))
        frame = CreateFrameOp(freq, StringAttr("q0/measure"))
        duration = ConstantOp(TimeAttr(1e6))
        acquire = AcquireOp(frame, duration)
        amp = ConstantOp(AmplitudeAttr(0.3))
        width = ConstantOp(TimeAttr(40e3))
        waveform = SquareWaveformOp(width, amp)
        pulse = PulseOp(acquire.frame_result, waveform)
        analysis = build_frame_lineage_analysis(
            _module_with_main(
                [
                    freq,
                    frame,
                    duration,
                    acquire,
                    amp,
                    width,
                    waveform,
                    pulse,
                    func.ReturnOp(),
                ]
            )
        )

        [lin] = analysis.lineages
        assert [n.op for n in lin.related_ops] == [frame, acquire, pulse]
        assert lin.port == "q0/measure"

    def test_raises_on_unbound_frame_operand(self):
        """Verify that analysis fails when a frame operand precedes its defining frame."""
        freq = ConstantOp(FrequencyAttr(5.1e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        duration = ConstantOp(TimeAttr(16e3))
        wait = WaitOp(frame, duration)
        module = _module_with_main([duration, wait, freq, frame, func.ReturnOp()])

        with pytest.raises(PassFailedException, match="Unbound frame operand"):
            build_frame_lineage_analysis(module)

    def test_nested_unbound_frame_operand_is_silently_skipped(self):
        """Verify that an unresolvable frame operand inside a nested region is silently
        ignored, unlike the entry-level case which raises."""
        block = Block(arg_types=[FrameType("q0/drive")])
        block.add_op(_FrameSideEffectOp(block.args[0]))
        container = _RegionBearingOp(Region(block))
        module = _module_with_main([container, func.ReturnOp()])

        analysis = build_frame_lineage_analysis(module)
        assert analysis.lineages == []

    def test_nested_create_frame_op_is_recorded_under_its_enclosing_container(self):
        """Verify that a CreateFrameOp created inside a nested region is itself the lineage
        member, with the enclosing container reported as the entry-block op."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame_op = CreateFrameOp(freq, StringAttr("q0/drive"))
        container = _RegionBearingOp(Region(Block([freq, frame_op])))
        module = _module_with_main([container, func.ReturnOp()])

        analysis = build_frame_lineage_analysis(module)

        [lin] = analysis.lineages
        assert lin.port == "q0/drive"
        assert lin.frame is frame_op.result
        assert [n.op for n in lin.related_ops] == [frame_op]
        assert lin.related_ops[0].parent.op is container
        assert lin.entry_ops == (container,)

    def test_lineage_for_result_resolves_any_owned_value(self):
        """Verify that lineage_for_result resolves any value claimed by a lineage, not just
        the root frame value."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        duration = ConstantOp(TimeAttr(16e3))
        wait = WaitOp(frame, duration)
        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame, duration, wait, func.ReturnOp()])
        )

        lin = analysis.lineage_for_frame(frame.result)
        assert analysis.lineage_for_result(frame.result) is lin
        assert analysis.lineage_for_result(wait.result) is lin
        assert analysis.lineage_for_result(duration.result) is None

    def test_lineage_for_frame_returns_none_for_non_root_owned_value(self):
        """Verify that lineage_for_frame only matches the root create_frame value, even
        though a derived value is owned by the same lineage."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        duration = ConstantOp(TimeAttr(16e3))
        wait = WaitOp(frame, duration)
        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame, duration, wait, func.ReturnOp()])
        )

        assert analysis.lineage_for_frame(wait.result) is None

    def test_region_bearing_op_without_frame_ref_is_excluded(self):
        """Verify that a region-bearing entry op with no frame references is ignored."""
        zero = ArithConstantOp.from_int_and_width(0, IndexType())
        one = ArithConstantOp.from_int_and_width(1, IndexType())
        ten = ArithConstantOp.from_int_and_width(10, IndexType())
        loop = scf.ForOp(zero, ten, one, [], Block(arg_types=[IndexType()]))
        module = _module_with_main([zero, ten, one, loop, func.ReturnOp()])

        analysis = build_frame_lineage_analysis(module)
        assert analysis.lineages == []

    def test_region_bearing_op_outside_lineage_is_not_attributed(self):
        """Verify that a region-bearing op is only attributed when the frame is referenced
        inside its own body.

        A region-bearing op sitting alongside an unrelated frame lineage, with no reference
        to that frame anywhere in its body, must not be added to that lineage's related ops.
        """
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame_op = CreateFrameOp(freq, StringAttr("q0/drive"))
        zero = ArithConstantOp.from_int_and_width(0, IndexType())
        one = ArithConstantOp.from_int_and_width(1, IndexType())
        ten = ArithConstantOp.from_int_and_width(10, IndexType())
        loop = scf.ForOp(zero, ten, one, [], Block(arg_types=[IndexType()]))
        module = _module_with_main([freq, frame_op, zero, ten, one, loop, func.ReturnOp()])

        analysis = build_frame_lineage_analysis(module)

        lin = analysis.lineage_for_frame(frame_op.result)
        assert lin is not None
        assert [n.op for n in lin.related_ops] == [frame_op]

    def test_region_bearing_op_with_frame_ref_is_attributed_to_lineage(self):
        """Verify that a region-bearing entry op referencing a frame is added to its
        lineage."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame_op = CreateFrameOp(freq, StringAttr("q0/drive"))
        side_effect = _FrameSideEffectOp(frame_op)
        container = _RegionBearingOp(Region(Block([side_effect])))
        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame_op, container, func.ReturnOp()])
        )

        lin = analysis.lineage_for_frame(frame_op.result)
        assert lin is not None
        assert [n.op for n in lin.related_ops] == [frame_op, side_effect]
        assert lin.entry_ops == (frame_op, container)

    def test_region_bearing_op_shared_by_two_frames_is_a_shared_entry_op_only(self):
        """Verify that a region enclosing two frames keeps their members distinct, and is
        reported through entry_ops rather than as a shared operation."""
        freq_0 = ConstantOp(FrequencyAttr(4.8e9))
        freq_1 = ConstantOp(FrequencyAttr(5.2e9))
        frame_0 = CreateFrameOp(freq_0, StringAttr("q0/drive"))
        frame_1 = CreateFrameOp(freq_1, StringAttr("q1/drive"))
        side_effect_0 = _FrameSideEffectOp(frame_0)
        side_effect_1 = _FrameSideEffectOp(frame_1)
        container = _RegionBearingOp(Region(Block([side_effect_0, side_effect_1])))
        analysis = build_frame_lineage_analysis(
            _module_with_main(
                [freq_0, freq_1, frame_0, frame_1, container, func.ReturnOp()]
            )
        )

        lin_0 = analysis.lineage_for_frame(frame_0.result)
        lin_1 = analysis.lineage_for_frame(frame_1.result)
        assert lin_0 is not None and [n.op for n in lin_0.related_ops] == [
            frame_0,
            side_effect_0,
        ]
        assert lin_1 is not None and [n.op for n in lin_1.related_ops] == [
            frame_1,
            side_effect_1,
        ]
        assert lin_0.entry_ops == (frame_0, container)
        assert lin_1.entry_ops == (frame_1, container)
        # The container encloses both lineages but belongs to neither, so it is a
        # fission candidate rather than a genuinely shared operation.
        assert analysis.shared_ops == ()
        assert analysis.lineages_for_op(container) == ()

    def test_frame_operand_without_frame_result_keeps_partition(self):
        """Verify that frame-consuming side effects remain attached to their lineage."""
        freq = ConstantOp(FrequencyAttr(5.1e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        side_effect = _FrameSideEffectOp(frame)
        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame, side_effect, func.ReturnOp()])
        )
        [lin] = analysis.lineages
        assert [n.op for n in lin.related_ops] == [frame, side_effect]

    def test_raises_when_multiple_entry_functions_exist(self):
        """Verify that analysis requires at most one entry function."""
        main_a = func.FuncOp("main_a", ((), ()), Region(Block([func.ReturnOp()])))
        main_b = func.FuncOp("main_b", ((), ()), Region(Block([func.ReturnOp()])))
        module = ModuleOp([main_a, main_b])
        with pytest.raises(PassFailedException, match="single entry function"):
            build_frame_lineage_analysis(module)

    def test_raises_when_module_mixes_function_and_top_level_ops(self):
        """Verify that analysis rejects modules mixing entry shapes."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        main = func.FuncOp("main", ((), ()), Region(Block([func.ReturnOp()])))
        module = ModuleOp([main, freq, frame])
        with pytest.raises(PassFailedException, match="either a flat module"):
            build_frame_lineage_analysis(module)

    def test_raises_for_ambiguous_multi_frame_result_mapping(self):
        """Verify that ambiguous multi-frame result ownership is rejected."""
        freq_0 = ConstantOp(FrequencyAttr(4.8e9))
        freq_1 = ConstantOp(FrequencyAttr(5.2e9))
        frame_0 = CreateFrameOp(freq_0, StringAttr("q0/drive"))
        frame_1 = CreateFrameOp(freq_1, StringAttr("q1/drive"))
        ambiguous = _AmbiguousMergeOp(frame_0, frame_1)
        module = _module_with_main(
            [freq_0, freq_1, frame_0, frame_1, ambiguous, func.ReturnOp()]
        )
        with pytest.raises(PassFailedException, match="Cannot map frame results"):
            build_frame_lineage_analysis(module)

    def test_sync_with_duplicate_frame_operand_is_recorded_once(self):
        """Verify that duplicate operands in one sync do not duplicate lineage entries."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        sync = SynchronizeOp(frame, frame)
        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame, sync, func.ReturnOp()])
        )
        [lin] = analysis.lineages
        assert [n.op for n in lin.related_ops] == [frame, sync]

    def test_claim_gives_value_the_lineage_without_adding_an_op(self):
        """Verify that claim makes a value resolve to a lineage and records no operation."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame, func.ReturnOp()])
        )
        [lin] = analysis.lineages
        lane = Block(arg_types=[FrameType("q0/drive")]).args[0]

        analysis.claim(lane, lin)

        assert analysis.lineage_for_result(lane) is lin
        assert lin.ops == (frame,)

    def test_compute_pass_apply_sets_analysis(self):
        """Verify that the compute pass stores the analysis it produces."""
        freq = ConstantOp(FrequencyAttr(4.8e9))
        frame = CreateFrameOp(freq, StringAttr("q0/drive"))
        module = _module_with_main([freq, frame, func.ReturnOp()])
        pass_instance = FrameLineagePass()
        pass_instance.apply(Context(), module)
        assert pass_instance.analysis is not None


class TestFrameLineageThroughParallel:
    def test_op_after_parallel_at_entry_level_joins_parent_lineage(self):
        """Verify that the op after a pulse.parallel resolves to the parent lineage, rather
        than raising "Unbound frame operand"."""
        freq = ConstantOp(FrequencyAttr(5.1e9))
        frame = CreateFrameOp(freq, StringAttr("q0/measure"))
        readout = _readout(frame)

        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame, *readout.ops, func.ReturnOp()])
        )

        [lin] = analysis.lineages
        assert lin.ops[-1] is readout.after
        assert analysis.lineage_for_result(readout.after.result) is lin

    def test_op_after_parallel_inside_shot_loop_joins_parent_lineage(self):
        """Verify that a read-out inside the shot loop, where the importer creates frames,
        is kept in the lineage rather than dropped without an error."""
        freq = ConstantOp(FrequencyAttr(5.1e9))
        frame = CreateFrameOp(freq, StringAttr("q0/measure"))
        readout = _readout(frame)
        loop, loop_ops = _shot_loop([freq, frame, *readout.ops])

        analysis = build_frame_lineage_analysis(
            _module_with_main([*loop_ops, func.ReturnOp()])
        )

        [lin] = analysis.lineages
        assert lin.ops == (
            frame,
            readout.parallel,
            readout.pulse,
            readout.wait,
            readout.acquire,
            readout.after,
        )
        assert lin.entry_ops == (loop,)

    def test_parallel_its_region_ops_and_frame_result_join_parent_lineage(self):
        """Verify that the pulse.parallel, each pulse, acquisition and wait in its region,
        its lanes and its frame result all belong to the parent frame's lineage, in
        encounter order."""
        freq = ConstantOp(FrequencyAttr(5.1e9))
        frame = CreateFrameOp(freq, StringAttr("q0/measure"))
        readout = _readout(frame)

        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame, *readout.ops, func.ReturnOp()])
        )

        [lin] = analysis.lineages
        assert lin.ops == (
            frame,
            readout.parallel,
            readout.pulse,
            readout.wait,
            readout.acquire,
            readout.after,
        )
        assert analysis.lineages_for_op(readout.parallel) == (lin,)
        assert analysis.lineage_for_result(readout.parallel.frame_result) is lin
        for lane in readout.parallel.lanes:
            assert analysis.lineage_for_result(lane) is lin

    def test_parallel_region_ops_are_enclosed_by_the_parallel(self):
        """Verify that ops in the region point at the node related_ops records for the
        pulse.parallel, not a copy of it, so an entry-level pulse.parallel is the entry op
        that carries them."""
        freq = ConstantOp(FrequencyAttr(5.1e9))
        frame = CreateFrameOp(freq, StringAttr("q0/measure"))
        readout = _readout(frame)

        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame, *readout.ops, func.ReturnOp()])
        )

        [lin] = analysis.lineages
        [parallel_node] = [n for n in lin.related_ops if n.op is readout.parallel]
        inner = [n for n in lin.related_ops if n.op in (readout.pulse, readout.acquire)]
        assert len(inner) == 2
        assert all(n.parent is parallel_node for n in inner)
        assert lin.entry_ops == (frame, readout.parallel, readout.after)

    def test_parallel_acquisitions_belong_to_no_lineage(self):
        """Verify that acquisitions, inside the region or yielded from it, join no lineage,
        as for the acquisition from pulse.acquire."""
        freq = ConstantOp(FrequencyAttr(5.1e9))
        frame = CreateFrameOp(freq, StringAttr("q0/measure"))
        readout = _readout(frame)

        analysis = build_frame_lineage_analysis(
            _module_with_main([freq, frame, *readout.ops, func.ReturnOp()])
        )

        [yielded] = readout.parallel.acquisitions
        assert analysis.lineage_for_result(yielded) is None
        assert analysis.lineage_for_result(readout.acquire.acquisition_result) is None

    def test_one_parallel_per_readout_gives_one_lineage_per_readout_frame(self):
        """Verify that two read-outs on two frames give two lineages that share no op."""
        freq_0 = ConstantOp(FrequencyAttr(5.1e9))
        freq_1 = ConstantOp(FrequencyAttr(5.3e9))
        frame_0 = CreateFrameOp(freq_0, StringAttr("q0/measure"))
        frame_1 = CreateFrameOp(freq_1, StringAttr("q1/measure"))
        readout_0 = _readout(frame_0)
        readout_1 = _readout(frame_1)
        _, loop_ops = _shot_loop(
            [freq_0, freq_1, frame_0, frame_1, *readout_0.ops, *readout_1.ops]
        )

        analysis = build_frame_lineage_analysis(
            _module_with_main([*loop_ops, func.ReturnOp()])
        )

        lin_0 = analysis.lineage_for_frame(frame_0.result)
        lin_1 = analysis.lineage_for_frame(frame_1.result)
        assert analysis.lineages == [lin_0, lin_1]
        assert readout_0.parallel in lin_0.ops and readout_0.after in lin_0.ops
        assert readout_1.parallel in lin_1.ops and readout_1.after in lin_1.ops
        assert set(lin_0.ops).isdisjoint(lin_1.ops)
        assert analysis.shared_ops == ()

    def test_parallel_on_unbound_frame_raises_at_entry_level(self):
        """Verify that a pulse.parallel before its frame is made raises, like any other op
        at entry level."""
        freq = ConstantOp(FrequencyAttr(5.1e9))
        frame = CreateFrameOp(freq, StringAttr("q0/measure"))
        readout = _readout(frame)
        module = _module_with_main([*readout.ops, freq, frame, func.ReturnOp()])

        with pytest.raises(
            PassFailedException, match=r"Unbound frame operand.*pulse\.parallel"
        ):
            build_frame_lineage_analysis(module)

    def test_nested_parallel_on_unbound_frame_is_silently_skipped(self):
        """Verify that a nested pulse.parallel on a frame no lineage owns is skipped without
        an error, like other nested ops."""
        block = Block(arg_types=[FrameType("q0/measure")])
        block.add_ops(_readout(block.args[0]).ops)
        container = _RegionBearingOp(Region(block))

        analysis = build_frame_lineage_analysis(
            _module_with_main([container, func.ReturnOp()])
        )

        assert analysis.lineages == []
