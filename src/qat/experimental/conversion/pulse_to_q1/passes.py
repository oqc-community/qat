# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Pass and pipeline definitions for the Pulse-to-Q1 conversion."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from math import isfinite

from numpy import prod
from xdsl.context import Context
from xdsl.dialects.arith import AddiOp, ConstantOp as ArithConstantOp, MuliOp
from xdsl.dialects.builtin import IndexType, IntAttr, ModuleOp
from xdsl.dialects.scf import ForOp
from xdsl.ir import Operation, SSAValue
from xdsl.irdl import IRDLOperation
from xdsl.passes import ModulePass, PassPipeline
from xdsl.pattern_rewriter import GreedyRewritePatternApplier, PatternRewriteWalker
from xdsl.rewriter import Rewriter
from xdsl.transforms.dead_code_elimination import DeadCodeElimination
from xdsl.transforms.reconcile_unrealized_casts import ReconcileUnrealizedCastsPass
from xdsl.utils.exceptions import PassFailedException

from qat.experimental.backend.qblox.pre_emission_verification import (
    QbloxPreEmissionVerificationPass,
)
from qat.experimental.conversion.pulse_to_q1.hardware_binding import (
    QbloxHardwareBindingPass,
)
from qat.experimental.conversion.pulse_to_q1.pre_q1_ir import PreQ1AcquireOp
from qat.experimental.conversion.pulse_to_q1.rewrite_patterns import (
    create_pulse_to_q1_legalisation_patterns,
    create_pulse_to_q1_lowering_patterns,
)
from qat.experimental.conversion.pulse_to_q1.sequence_convention import (
    QbloxSequenceInitialisationPass,
)
from qat.experimental.conversion.pulse_to_q1.sequence_outlining import Q1OutliningPass
from qat.experimental.dialect.pulse.ir import (
    AcquireOp,
    AmplitudeAttr,
    ConstantOp,
    CreateFrameOp,
    IntegrateOp,
    PhaseSetOp,
    PhaseShiftOp,
    SquareWaveformOp,
    StartContinuousWaveformOp,
    TimeAttr,
    WaitOp,
)
from qat.experimental.dialect.pulse.utils import (
    extract_frequency_hz,
    extract_phase_radians,
    extract_time_ps,
)
from qat.experimental.dialect.q1 import (
    DurationImm,
    UpdParamImmOp,
    WaitSyncImmOp,
    WaitSyncRsOp,
)
from qat.experimental.dialect.q1.ir.traits import (
    LatchesParametersTrait,
    UpdatesParameterTrait,
)
from qat.experimental.dialect.q1.transforms.reg_alloc import (
    LinearScanRegisterAllocationPass,
)
from qat.experimental.dialect.q1.transforms.verify_allocation import VerifyQ1AllocationPass
from qat.experimental.dialect.q1_cf.transforms.linearise_q1_cf import LineariseQ1CfToQ1Pass
from qat.experimental.dialect.q1_scf.transforms.lower_scf import LowerScfToQ1ScfPass
from qat.experimental.dialect.q1_scf.transforms.lower_to_cf import LowerQ1ScfToQ1CfPass
from qat.experimental.dialect.q1_sequence.ir.ops import SequenceOp
from qat.experimental.passes.invariant import InvariantPassPipeline
from qat.experimental.passes.pass_ordering import OrderedPass, OrderedPassPipeline
from qat.experimental.system_data.canonical.schema import CanonicalSystemData
from qat.experimental.system_data.hardware.qblox import (
    DEFAULT_QBLOX_TARGET,
    QbloxTargetDescription,
)
from qat.experimental.system_data.view_provider import ViewProvider


@dataclass(frozen=True)
class Q1PulseValidationPass(OrderedPass, ModulePass):
    """Validate QBlox-specific pre-conditions on constant Pulse operands.

    Enforces hardware constraints that cannot be expressed as Pulse dialect invariants,
    ahead of legalisation and lowering. Dynamic waits, frame frequencies, continuous
    amplitudes, and phase operands are rejected because no Q1 lowering exists for them:
    Q1 phase instructions only accept an immediate, so a dynamic phase would require a
    real radians-to-NCO-steps runtime conversion that does not exist.

    The following constraints are enforced:

    * ``pulse.wait`` constant duration: finite, non-negative, an integer number of
      nanoseconds, and either zero or at least the minimum Q1 RT duration.
    * ``pulse.square_waveform`` constant width and amplitude components in ``[-1, 1]``,
      with a width at least the minimum Q1 RT duration and aligned to the RT duration
      resolution.
    * ``pulse.create_frame`` constant frequency: finite.
    * ``pulse.phase_set`` and ``pulse.phase_shift`` constant phase: finite.
    """

    name = "q1-pulse-validation"
    target_data: QbloxTargetDescription = field(default=DEFAULT_QBLOX_TARGET)

    def required_predecessors(self) -> frozenset[type[ModulePass]]:
        return frozenset(
            {
                Q1OutliningPass,
                QbloxHardwareBindingPass,
                QbloxSequenceInitialisationPass,
            }
        )

    def runs_before(self) -> frozenset[type[ModulePass]]:
        return frozenset({Q1PulseLegalisationPass})

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        for pulse_op in op.walk():
            if isinstance(pulse_op, WaitOp):
                self._validate_wait(pulse_op)
            elif isinstance(pulse_op, CreateFrameOp):
                self._validate_create_frame(pulse_op)
            elif isinstance(pulse_op, StartContinuousWaveformOp):
                self._validate_amplitude(pulse_op)
            elif isinstance(pulse_op, SquareWaveformOp):
                self._validate_square_waveform(pulse_op)
            elif isinstance(pulse_op, PhaseSetOp | PhaseShiftOp):
                self._validate_phase(pulse_op)

    def _validate_wait(self, op: WaitOp) -> None:
        if not isinstance(op.duration.owner, ConstantOp):
            raise PassFailedException("Dynamic pulse.wait duration is not supported.")
        duration_ns = self._validate_time_to_nanoseconds(
            op.name, "duration", extract_time_ps(op)
        )
        minimum = self.target_data.q1asm.min_rt_duration_ns
        if 0 < duration_ns < minimum:
            raise PassFailedException(
                f"{op.name} duration must be 0 or at least the {minimum} ns minimum RT "
                f"duration. Got {duration_ns} ns."
            )
        resolution = self.target_data.q1asm.rt_duration_resolution_ns
        if duration_ns % resolution:
            raise PassFailedException(
                f"{op.name} duration must align to the {resolution} ns RT duration "
                f"resolution. Got {duration_ns} ns."
            )

    @staticmethod
    def _validate_time_to_nanoseconds(
        op_name: str, operand_name: str, picoseconds: int
    ) -> int:
        # Integers are inherently finite; skip float conversion to avoid OverflowError
        # on sufficiently large valid TimeAttr values.
        if isinstance(picoseconds, float) and not isfinite(picoseconds):
            raise PassFailedException(
                f"{op_name} {operand_name} must be finite. Got {picoseconds}."
            )
        if picoseconds < 0:
            raise PassFailedException(
                f"{op_name} {operand_name} must be non-negative. Got {picoseconds}."
            )

        ns_int, remainder_ps = divmod(picoseconds, 1_000)
        if 0 < picoseconds < 1_000:
            raise PassFailedException(
                f"{op_name} {operand_name} smaller than one nanosecond is illegal. "
                f"Got {picoseconds / 1e3} ns."
            )

        if remainder_ps:
            raise PassFailedException(
                f"{op_name} {operand_name} must be a whole number of nanoseconds. "
                f"Got {picoseconds / 1e3} ns."
            )
        return ns_int

    def _validate_create_frame(self, op: CreateFrameOp) -> None:
        if not isinstance(op.frequency.owner, ConstantOp):
            raise PassFailedException(
                "Dynamic pulse.create_frame frequency is not supported."
            )
        frequency_hz = extract_frequency_hz(op)
        if not isfinite(frequency_hz):
            raise PassFailedException(
                f"{op.name} frequency must be finite. Got {frequency_hz}."
            )

    def _validate_phase(self, op: PhaseSetOp | PhaseShiftOp) -> None:
        if not isinstance(op.phase.owner, ConstantOp):
            raise PassFailedException(f"Dynamic {op.name} phase is not supported.")
        radians = extract_phase_radians(op)
        if not isfinite(radians):
            raise PassFailedException(f"{op.name} phase must be finite. Got {radians}.")

    @staticmethod
    def _validate_amplitude(op: StartContinuousWaveformOp) -> None:
        Q1PulseValidationPass._validate_amplitude_operand(op.name, op.amplitude)

    @staticmethod
    def _validate_amplitude_operand(op_name: str, amplitude_operand: SSAValue) -> None:
        if not isinstance(amplitude_operand.owner, ConstantOp):
            raise PassFailedException(f"Dynamic {op_name} amplitude is not supported.")
        amplitude = amplitude_operand.owner.value
        if not isinstance(amplitude, AmplitudeAttr):
            raise PassFailedException(f"{op_name} expects a pulse.amplitude constant.")
        value = amplitude.literal_value
        if not isfinite(value.real) or not isfinite(value.imag):
            raise PassFailedException(f"{op_name} amplitude must be finite. Got {value}.")
        if not (-1 <= value.real <= 1 and -1 <= value.imag <= 1):
            raise PassFailedException(
                f"{op_name} amplitude components must be within [-1, 1]. Got {value}."
            )

    def _validate_square_waveform(self, op: SquareWaveformOp) -> None:
        self._validate_amplitude_operand(op.name, op.amplitude)

        width = op.width.owner
        if not isinstance(width, ConstantOp):
            raise PassFailedException(
                "Dynamic pulse.square_waveform width is not supported."
            )
        if not isinstance(width.value, TimeAttr):
            raise PassFailedException(
                "pulse.square_waveform width must be a pulse.time constant. "
                f"Got {width.value!r} ({type(width.value).__name__})."
            )

        width_ns = self._validate_time_to_nanoseconds(
            op.name, "width", width.value.literal_value
        )

        min_width_ns = self.target_data.q1asm.min_rt_duration_ns
        if width_ns < min_width_ns:
            raise PassFailedException(
                f"pulse.square_waveform width must be at least {min_width_ns} ns "
                f"(minimum RT duration). Got {width_ns} ns."
            )
        resolution = self.target_data.q1asm.rt_duration_resolution_ns
        if width_ns % resolution:
            raise PassFailedException(
                "pulse.square_waveform width must align to the RT duration resolution "
                f"({resolution} ns). Got {width_ns} ns."
            )


@dataclass(frozen=True)
class Q1PulseLegalisationPass(OrderedPass, ModulePass):
    """Apply Pulse phase legalisation before Pulse-to-Q1 lowering.

    This stage applies the legalisation pattern set to Pulse-level operands after
    validation. The pattern set is expected to grow over time as more Pulse operations
    acquire legalisation support.
    """

    name = "q1-pulse-legalisation"
    target_data: QbloxTargetDescription = field(default=DEFAULT_QBLOX_TARGET)

    def required_predecessors(self) -> frozenset[type[ModulePass]]:
        return frozenset({Q1PreAcquireTransformationPass})

    def runs_before(self) -> frozenset[type[ModulePass]]:
        return frozenset({PulseToQ1LoweringPass})

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        PatternRewriteWalker(
            GreedyRewritePatternApplier(
                create_pulse_to_q1_legalisation_patterns(self.target_data)
            ),
            apply_recursively=False,
        ).rewrite_module(op)


@dataclass
class AcquireAnalysisStack:
    """Mutable stack state tracked while walking the enclosing loop nest.

    Both lists behave as stacks that are pushed on entry to an ``scf.for`` and popped on
    exit, so at any acquire they describe exactly the loops surrounding it.

    :ivar for_op_number_repeats: A stack tracking the number of repetitions of each
        enclosing ``scf.for`` loop.
    :ivar for_op_indexes: Induction-variable SSA values of the currently enclosing
        ``scf.for`` loops, aligned with ``for_op_number_repeats``.
    """

    for_op_number_repeats: list[int]
    for_op_indexes: list[SSAValue[IndexType]]


@dataclass(frozen=True)
class Q1PreAcquireTransformationPass(OrderedPass, ModulePass):
    """Lower ``pulse.acquire`` to :class:`PreQ1AcquireOp` with QBlox acquisition context.

    QBlox acquires need a result store index (bin) and a repetition count, neither of which
    is expressed by ``pulse.acquire`` itself. This pass walks the module, tracking the
    enclosing ``scf.for`` nest, and for each ``pulse.acquire`` computes:

    * a ``store_idx`` from the loop induction variables, so each iteration writes to a
      distinct bin, and
    * ``number_runs`` from the product of the enclosing loop trip counts.

    It then replaces the ``pulse.acquire`` with an equivalent :class:`PreQ1AcquireOp`
    carrying that context, ready for the context-free lowering in
    :class:`RewritePreQ1AcquireOp`.

    Assumes there are no ``scf.while`` loops and that all ``scf.for`` bounds are constant.
    """

    name = "acquire-pre-q1-transformation"

    def required_predecessors(self) -> frozenset[type[ModulePass]]:
        return frozenset({Q1PulseValidationPass})

    def runs_before(self) -> frozenset[type[ModulePass]]:
        return frozenset({Q1PulseLegalisationPass, LowerScfToQ1ScfPass})

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        """Run the transformation over ``op`` in place.

        :param ctx: The xDSL context, unused but present for the pass interface.
        :param op: The module to transform.
        """
        _ = self._walk_op(
            op, AcquireAnalysisStack(for_op_number_repeats=[], for_op_indexes=[])
        )

    @staticmethod
    def _on_enter(op: ForOp, for_data: AcquireAnalysisStack) -> AcquireAnalysisStack:
        """Push loop state when entering an ``scf.for``.

        :param op: The ``scf.for`` operation being entered.
        :param for_data: The analysis state to update.
        :returns: The updated analysis state.
        :raises PassFailedException: If the loop has non-constant bounds or a non-``index``
            induction variable.
        """
        if any(
            not isinstance(v_op.owner, ArithConstantOp) for v_op in [op.ub, op.lb, op.step]
        ):
            raise PassFailedException("Dynamic For loop bounds not currently supported.")

        # Constant bounds are guaranteed above, so the trip count is known statically.
        ub_int = op.ub.owner.value.value.data
        lb_int = op.lb.owner.value.value.data
        step_int = op.step.owner.value.value.data
        repetitions = int((ub_int - lb_int) / step_int)
        if repetitions < 0:
            raise PassFailedException("For loop has negative repeat count.")
        for_data.for_op_number_repeats.append(repetitions)

        index_ssa = op.body.block.args[0]
        if index_ssa.type != IndexType():
            raise PassFailedException("For loop index must be of IndexType.")
        for_data.for_op_indexes.append(index_ssa)
        return for_data

    @staticmethod
    def _on_exit(for_data: AcquireAnalysisStack) -> AcquireAnalysisStack:
        """Pop loop state when leaving an ``scf.for``.

        :param for_data: The analysis state to update.
        :returns: The updated analysis state.
        """
        del for_data.for_op_number_repeats[-1]
        del for_data.for_op_indexes[-1]
        return for_data

    @staticmethod
    def _generate_acquire_ops(
        acquire_op: AcquireOp, for_data: AcquireAnalysisStack
    ) -> list[IRDLOperation]:
        """Build the replacement ops for a single ``pulse.acquire``.

        Derives the acquisition's store index (bin) from the enclosing loop induction
        variables and its repetition count from the loop trip counts, emitting any helper
        ops needed to materialise the store index followed by the :class:`PreQ1AcquireOp`
        itself.

        :param acquire_op: The ``pulse.acquire`` op being lowered.
        :param for_data: The loop-nest analysis state describing the enclosing loops.
        :returns: The ordered replacement ops, ending with the ``PreQ1AcquireOp``.
        """
        new_ops: list[IRDLOperation] = []

        # Derive the per-iteration store index from the enclosing loops.
        if len(for_data.for_op_indexes) == 1:
            # Single loop: the induction variable is the bin index.
            store_idx = for_data.for_op_indexes[-1]
        elif len(for_data.for_op_indexes) > 1:
            # Flatten the enclosing induction variables into a single row-major bin
            # index, with the outermost loop most significant.
            #
            # For loops with trip counts r_0 (outermost) .. r_{m-1} (innermost) and
            # induction variables i_0 .. i_{m-1}, the flattened store index is:
            #     idx = i_0 * (r_1 * r_2 * ... * r_{m-1})
            #         + i_1 * (r_2 * ... * r_{m-1})
            #         + ...
            #         + i_{m-2} * r_{m-1}
            #         + i_{m-1}
            # evaluated via:
            #     acc = i_0
            #     for j in 1 .. m-1:  acc = acc * r_j + i_j

            index_acc = for_data.for_op_indexes[0]
            for index_j, repeats_j in zip(
                for_data.for_op_indexes[1:],
                for_data.for_op_number_repeats[1:],
                strict=True,
            ):
                repeats_op = ArithConstantOp.from_int_and_width(repeats_j, IndexType())
                scaled_op = MuliOp(index_acc, repeats_op.result)
                sum_op = AddiOp(scaled_op.result, index_j)
                new_ops.extend([repeats_op, scaled_op, sum_op])
                index_acc = sum_op.result
            store_idx = index_acc
        else:
            # No enclosing loop: a single acquisition into bin 0.
            const_index = ArithConstantOp.from_int_and_width(0, IndexType())
            new_ops.append(const_index)
            store_idx = const_index.result

        acquisition_uses = list(acquire_op.acquisition_result.uses)
        if len(acquisition_uses) > 1 or any(
            not isinstance(use.operation, IntegrateOp) for use in acquisition_uses
        ):
            raise PassFailedException(
                "pulse.acquire result must be unused or consumed by one pulse.integrate "
                "operation before Q1 lowering."
            )

        new_ops.append(
            PreQ1AcquireOp(
                frame=acquire_op.frame,
                duration=acquire_op.duration,
                store_idx=store_idx,
                number_runs=IntAttr(int(prod(for_data.for_op_number_repeats))),
                integrated=bool(acquisition_uses),
                weights=acquire_op.weights,
                label=acquire_op.label,
            )
        )
        return new_ops

    def _walk_op(
        self, op: IRDLOperation, for_data: AcquireAnalysisStack
    ) -> AcquireAnalysisStack:
        """Recursively walk ``op`` and rewrite enclosed ``pulse.acquire`` ops.

        :param op: The operation to walk into.
        :param for_data: The loop-nest analysis state, maintained across the walk.
        :returns: The analysis state after visiting ``op`` and its children.
        """
        if isinstance(op, ForOp):
            for_data = self._on_enter(op, for_data)

        for region in op.regions:
            for block in region.blocks:
                for child_op in block.ops:
                    if isinstance(child_op, AcquireOp):
                        new_ops = self._generate_acquire_ops(child_op, for_data)
                        Rewriter.replace_op(
                            child_op,
                            new_ops,
                        )
                    else:
                        self._walk_op(child_op, for_data)

        if isinstance(op, ForOp):
            for_data = self._on_exit(for_data)
        return for_data


@dataclass(frozen=True)
class PulseToQ1LoweringPass(OrderedPass, ModulePass):
    """Apply the Pulse-to-Q1 rewrite stage inside outlined sequences.

    ``Q1OutliningPass`` first isolates one logical sequence envelope for each
    frame partition. This pass then traverses those envelopes and applies the
    per-operation rewrite set that converts Pulse-level instructions into the
    flat Q1 instruction dialect.
    """

    name = "pulse-to-q1-lowering"
    target_data: QbloxTargetDescription = field(default=DEFAULT_QBLOX_TARGET)

    def required_predecessors(self) -> frozenset[type[ModulePass]]:
        return frozenset(
            {
                Q1PreAcquireTransformationPass,
                Q1PulseLegalisationPass,
                QbloxHardwareBindingPass,
            }
        )

    def runs_before(self) -> frozenset[type[ModulePass]]:
        return frozenset({LowerScfToQ1ScfPass})

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        PatternRewriteWalker(
            GreedyRewritePatternApplier(
                create_pulse_to_q1_lowering_patterns(self.target_data)
            ),
            apply_recursively=False,
        ).rewrite_module(op)


def _pending_update_state(ops: Iterable[Operation]) -> bool | None:
    """Return whether a parameter update is still pending after ``ops`` run in order.

    :param ops: Operations in program order, including any nested regions.
    :returns: ``True`` if an update is pending, ``False`` if a latching instruction follows
        the last update, or ``None`` if the operations neither update nor latch.

    An operation with several regions is judged by its first region that updates or latches.
    Q1 has no branching operation, so this does not yet matter.
    """
    for op in reversed(list(ops)):
        if op.has_trait(UpdatesParameterTrait):
            return True
        if op.has_trait(LatchesParametersTrait):
            return False
        for region in op.regions:
            for nested in region.blocks:
                if (state := _pending_update_state(nested.ops)) is not None:
                    return state
    return None


def _is_wait_sync(op: Operation | None) -> bool:
    """Return whether ``op`` is a ``wait_sync`` with an immediate or register duration."""
    return isinstance(op, WaitSyncImmOp | WaitSyncRsOp)


def _is_shot_loop(op: Operation) -> bool:
    """Return whether ``op`` is a loop whose iterations start at a ``wait_sync``."""
    return isinstance(op, ForOp) and _is_wait_sync(op.body.block.first_op)


@dataclass(frozen=True)
class LatchPendingParametersPass(OrderedPass, ModulePass):
    """Latch pending parameter updates before each ``wait_sync`` and before ``stop``.

    The lowering leaves instructions such as ``set_ph_delta`` and ``set_awg_offs`` for the
    next timed instruction to latch. Before a ``wait_sync`` or ``stop`` that instruction
    comes too late or not at all: a square pulse's falling edge would stay high through the
    synchronisation wait, and a final phase update would land with the next shot's
    ``reset_ph``. This pass adds ``upd_param`` in front of them.

    It does not shift any operation within a shot: the added time comes only at the end of
    a shot or sequence, just before ``wait_sync`` or ``stop``, and ``wait_sync`` realigns
    the channels.

    Updates pending at the end of other loop bodies are left alone: the first timed
    instruction of the next iteration, or after the loop, latches them at the right time.
    """

    name = "latch-pending-parameters"
    target_data: QbloxTargetDescription = field(default=DEFAULT_QBLOX_TARGET)

    def required_predecessors(self) -> frozenset[type[ModulePass]]:
        return frozenset({PulseToQ1LoweringPass})

    def runs_before(self) -> frozenset[type[ModulePass]]:
        return frozenset({LowerScfToQ1ScfPass})

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        # TODO(COMPILER-1809): Replace this per-lowering latching rule with the decided
        # parameter-latching model.
        duration = DurationImm(self.target_data.q1asm.min_rt_duration_ns)
        for sequence in (nested for nested in op.walk() if isinstance(nested, SequenceOp)):
            blocks = [
                block
                for nested in sequence.walk()
                for region in nested.regions
                for block in region.blocks
            ]
            # Innermost blocks first, so an outer block sees a latch added inside a loop.
            for block in reversed(blocks):
                barriers = [
                    nested
                    for nested in block.ops
                    if _is_wait_sync(nested) or _is_shot_loop(nested)
                ]
                parent = block.parent_op()
                if parent is sequence or (parent is not None and _is_shot_loop(parent)):
                    barriers.append(block.last_op)
                for barrier in barriers:
                    ops = list(block.ops)
                    if _pending_update_state(ops[: ops.index(barrier)]):
                        block.insert_op_before(UpdParamImmOp(duration), barrier)


@dataclass(frozen=True)
class BoundDeadFrameEliminationPass(OrderedPass, ModulePass):
    """Erase frame metadata after binding and lowering have consumed it.

    This deliberately runs after :class:`PulseToQ1LoweringPass` rather than marking
    ``pulse.create_frame`` globally pure. Frames identify physical channels during outlining
    and binding, including channels with no timed instructions, so generic Pulse
    canonicalization must preserve them until that information has been captured.
    """

    name = "bound-dead-frame-elimination"

    # TODO(COMPILER-1281): Replace this cleanup with general dead-frame elimination.
    def required_predecessors(self) -> frozenset[type[ModulePass]]:
        return frozenset({PulseToQ1LoweringPass})

    def runs_before(self) -> frozenset[type[ModulePass]]:
        return frozenset({LowerScfToQ1ScfPass})

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        for sequence in (nested for nested in op.walk() if isinstance(nested, SequenceOp)):
            frames = [
                nested for nested in sequence.walk() if isinstance(nested, CreateFrameOp)
            ]
            for frame in frames:
                if frame.result.uses:
                    continue
                Rewriter.erase_op(frame)


@dataclass(frozen=True)
class _Q1AllocationPolicy:
    """Configure allocation activation at pipeline composition using the Q1 verifier.

    Pulse lowering may introduce unallocated Q1 values, so checks start only after
    successful register allocation. The policy delegates the SSA allocation predicate and
    checked-stage diagnostics rather than duplicating them in the runner.
    """

    initially_active = False

    def is_established_by(self, pass_: ModulePass) -> bool:
        """Recognise successful allocation as the start of the required invariant."""
        return isinstance(pass_, LinearScanRegisterAllocationPass)

    def verify(self, ctx: Context, op: ModuleOp, checked_stage: str | None) -> None:
        """Run VerifyQ1AllocationPass, naming checked_stage in allocation failures."""
        VerifyQ1AllocationPass(checked_stage=checked_stage).apply(ctx, op)


def create_qblox_configured_q1_pipeline(
    canonical_data: CanonicalSystemData | ViewProvider,
    target_data: QbloxTargetDescription = DEFAULT_QBLOX_TARGET,
    enforce_allocation_invariants: bool = False,
) -> PassPipeline:
    """Create the Pulse-to-emission-ready configured Qblox Q1 conversion pipeline.

    This is a Q1 conversion/configuration pipeline only: it assumes the input module has
    already been through Pulse-level preprocessing (see
    :meth:`~qat.experimental.dialect.pulse.transforms.pipeline.PulsePipelineManager.build_default_pipeline`).
    The experimental middleend runs Pulse preprocessing before the backend applies this
    pipeline.

    Binding runs immediately after outlining while ``pulse.create_frame`` still carries
    generator-selection metadata. Validation can therefore select the configured control or
    readout sequencer limits before legalisation and lowering.
    :class:`~xdsl.transforms.reconcile_unrealized_casts.ReconcileUnrealizedCastsPass` runs
    after all lowering (including the arith integer constant to ``q1.ir.move`` rewrite
    applied by :class:`PulseToQ1LoweringPass`) has substituted the values that made the
    index-to-Q1-register bridging casts identity casts, and before register allocation,
    which requires the module to be free of ``builtin.unrealized_conversion_cast``.

    When ``enforce_allocation_invariants`` is true, the pipeline checks the allocator's
    successful output and every later successful output using
    :class:`VerifyQ1AllocationPass`. This includes an additional allocation check after
    the final Qblox pre-emission verifier. The opt-in affects only the returned pipeline.
    Default callers retain the explicit checkpoints, and the separate Qblox emission
    gate is unchanged in both modes.

    :param canonical_data: Canonical hardware data or a shared provider for its views.
    :param target_data: Qblox limits used by Q1 lowering and final verification.
    :param enforce_allocation_invariants: Select runner-owned successful-output
        verification instead of the three scheduled allocation checkpoints.
    :returns: An ordered pipeline ending in Qblox pre-emission verification. The
        default is an :class:`~qat.experimental.passes.pass_ordering.OrderedPassPipeline`.
        Opting in returns an
        :class:`~qat.experimental.passes.invariant.InvariantPassPipeline`.
    """

    pipeline = OrderedPassPipeline(
        (
            Q1OutliningPass(target_data=target_data),
            QbloxHardwareBindingPass(canonical_data, target_data=target_data),
            QbloxSequenceInitialisationPass(target_data=target_data),
            Q1PulseValidationPass(target_data=target_data),
            Q1PreAcquireTransformationPass(),
            Q1PulseLegalisationPass(target_data=target_data),
            PulseToQ1LoweringPass(target_data=target_data),
            LatchPendingParametersPass(target_data=target_data),
            BoundDeadFrameEliminationPass(),
            DeadCodeElimination(),
            LowerScfToQ1ScfPass(),
            ReconcileUnrealizedCastsPass(),
            LinearScanRegisterAllocationPass(),
            VerifyQ1AllocationPass(checked_stage=LinearScanRegisterAllocationPass.name),
            LowerQ1ScfToQ1CfPass(),
            VerifyQ1AllocationPass(checked_stage=LowerQ1ScfToQ1CfPass.name),
            LineariseQ1CfToQ1Pass(),
            VerifyQ1AllocationPass(checked_stage=LineariseQ1CfToQ1Pass.name),
            QbloxPreEmissionVerificationPass(target_data=target_data),
        )
    )
    if enforce_allocation_invariants:
        return InvariantPassPipeline(
            tuple(
                pass_
                for pass_ in pipeline.passes
                if not isinstance(pass_, VerifyQ1AllocationPass)
            ),
            invariant=_Q1AllocationPolicy(),
        )
    return pipeline
