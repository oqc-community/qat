# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

import io
import math
from dataclasses import replace

import pytest
from frozendict import frozendict
from xdsl.context import Context
from xdsl.dialects import func, scf
from xdsl.dialects.arith import AddiOp, ConstantOp as ArithConstantOp, MuliOp
from xdsl.dialects.builtin import (
    IndexType,
    IntAttr,
    ModuleOp,
    StringAttr,
    UnrealizedConversionCastOp,
)
from xdsl.ir import Block, BlockArgument, Region
from xdsl.irdl import IRDLOperation, irdl_op_definition, result_def
from xdsl.printer import Printer
from xdsl.transforms.dead_code_elimination import DeadCodeElimination
from xdsl.transforms.reconcile_unrealized_casts import ReconcileUnrealizedCastsPass
from xdsl.utils.exceptions import PassFailedException

import qat.experimental.conversion.pulse_to_q1.passes as passes_module
from qat.experimental.conversion.pulse_to_q1.hardware_binding import (
    QbloxHardwareBindingPass,
)
from qat.experimental.conversion.pulse_to_q1.passes import (
    BoundDeadFrameEliminationPass,
    LatchPendingParametersPass,
    PulseToQ1LoweringPass,
    Q1PreAcquireTransformationPass,
    Q1PulseLegalisationPass,
    Q1PulseValidationPass,
    create_qblox_configured_q1_pipeline,
)
from qat.experimental.conversion.pulse_to_q1.pre_q1_ir import PreQ1AcquireOp
from qat.experimental.conversion.pulse_to_q1.sequence_outlining import Q1OutliningPass
from qat.experimental.dialect.pulse.ir import (
    AcquireOp,
    AcquisitionType,
    AdvancesTimeTrait,
    AmplitudeAttr,
    AmplitudeType,
    ConstantOp,
    CreateFrameOp,
    FrameType,
    FrequencyAttr,
    FrequencyType,
    IntegrateOp,
    PhaseAttr,
    PhaseSetOp,
    PhaseShiftOp,
    PhaseType,
    PulseOp,
    SquareWaveformOp,
    StartContinuousWaveformOp,
    TimeAttr,
    TimeType,
    WaitOp,
    WeightsAttr,
)
from qat.experimental.dialect.q1 import (
    AcquireImmRsImmOp,
    AcquireWeightedImmRsRsRsImmOp,
    DurationImm,
    IntRegisterType,
    MoveImmRdOp,
    NcoPhaseImm,
    NopOp,
    SetAwgOffsImmImmOp,
    SetPhDeltaImmOp,
    SI16Imm,
    StopOp,
    SU32Imm,
    UI5Imm,
    UpdParamImmOp,
    WaitSyncImmOp,
    WaitSyncRsOp,
)
from qat.experimental.dialect.q1_sequence import ModuleConfigAttr, SequenceOp
from qat.experimental.system_data.canonical.schema import (
    AttributeEntry,
    CanonicalSystemData,
    ChannelData,
    ExternalResourceData,
    OscillatorData,
    PortData,
)
from qat.experimental.system_data.hardware.qblox import (
    DEFAULT_QBLOX_TARGET,
    QbloxTargetDescription,
)
from qat.experimental.system_data.hardware.qblox.models import QbloxModuleKind
from qat.experimental.system_data.hardware.qblox.target import Q1SequencerType


def _module_with_main(ops) -> ModuleOp:
    return ModuleOp([func.FuncOp("main", ((), ()), Region(Block(ops)))])


@irdl_op_definition
class _DynamicPhaseSourceOp(IRDLOperation):
    name = "test.dynamic_phase_source"
    result = result_def(PhaseType)

    def __init__(self):
        super().__init__(result_types=[PhaseType()])


@irdl_op_definition
class _DynamicFrequencySourceOp(IRDLOperation):
    name = "test.dynamic_frequency_source"
    result = result_def(FrequencyType)

    def __init__(self):
        super().__init__(result_types=[FrequencyType()])


@irdl_op_definition
class _DynamicAmplitudeSourceOp(IRDLOperation):
    name = "test.dynamic_amplitude_source"
    result = result_def(AmplitudeType)

    def __init__(self):
        super().__init__(result_types=[AmplitudeType()])


@irdl_op_definition
class _DynamicTimeSourceOp(IRDLOperation):
    name = "test.dynamic_time_source"
    result = result_def(TimeType)

    def __init__(self):
        super().__init__(result_types=[TimeType()])


def _sequence_module(
    *ops,
    channel_id="q0_drive",
    module_kind: QbloxModuleKind | None = None,
    seq_idx: int | None = None,
) -> ModuleOp:
    allocation = (
        {
            "instrument_id": "cluster",
            "slot_idx": 1,
            "seq_idx": seq_idx,
            "module_config": ModuleConfigAttr(1, "cluster", module_kind),
        }
        if module_kind is not None and seq_idx is not None
        else {}
    )
    return ModuleOp([SequenceOp(channel_id, [*ops, StopOp()], **allocation)])


def _frame(channel_id: str = "q0/drive") -> tuple[ConstantOp, CreateFrameOp]:
    freq = ConstantOp(FrequencyAttr(4.8e9))
    return freq, CreateFrameOp(freq, StringAttr(channel_id))


def _square_pulse_module(
    width: TimeAttr,
    *,
    module_kind: QbloxModuleKind | None = None,
    seq_idx: int | None = None,
) -> ModuleOp:
    frequency, frame = _frame()
    width_constant = ConstantOp(width)
    amplitude = ConstantOp(AmplitudeAttr(0.5))
    waveform = SquareWaveformOp(width_constant, amplitude)
    pulse = PulseOp(frame, waveform)
    return _sequence_module(
        frequency,
        frame,
        width_constant,
        amplitude,
        waveform,
        pulse,
        module_kind=module_kind,
        seq_idx=seq_idx,
    )


def _sequence_body_ops(module: ModuleOp) -> list:
    [seq] = [op for op in module.body.block.ops if isinstance(op, SequenceOp)]
    return list(seq.body.block.ops)


def _canonical_data() -> CanonicalSystemData:
    resource = ExternalResourceData(
        id="module",
        object_type="QCM-RF",
        attributes=(
            AttributeEntry(
                key="baseband",
                value={
                    "instrument_id": "cluster0",
                    "slot_idx": 2,
                    "config": {
                        "sequencers": {"0": {"connection": {"bulk_value": ["out0"]}}}
                    },
                },
            ),
        ),
    )
    return CanonicalSystemData(
        ports=(
            PortData(
                id="q0.drive",
                sample_time=1000,
                block_size=4,
                min_blocks=1,
                max_blocks=-1,
                external_resource_id=resource.id,
            ),
        ),
        oscillators=(
            OscillatorData(
                id="lo0",
                frequency=4_600_000_000,
                external_resource_id="lo-resource",
            ),
        ),
        channels=(
            ChannelData(
                id="q0.drive.channel",
                port_id="q0.drive",
                frequency=4_800_000_000,
                oscillator_reference="lo0",
            ),
        ),
        external_resources=(
            resource,
            ExternalResourceData(id="lo-resource", object_type="oscillator"),
        ),
    )


def test_configured_q1_pipeline_has_defensive_pass_order():
    pipeline = create_qblox_configured_q1_pipeline(_canonical_data())

    assert [pass_.name for pass_ in pipeline.passes] == [
        "pulse-to-q1-outlining",
        "qblox-hardware-binding",
        "qblox-sequence-initialisation",
        "q1-pulse-validation",
        "acquire-pre-q1-transformation",
        "q1-pulse-legalisation",
        "pulse-to-q1-lowering",
        "latch-pending-parameters",
        "bound-dead-frame-elimination",
        "dce",
        "lower-scf-to-q1-scf",
        "reconcile-unrealized-casts",
        "q1-lin-scan-reg-alloc",
        "q1-verify-allocation",
        "lower-q1-scf-to-q1-cf",
        "q1-verify-allocation",
        "linearise-q1-cf-to-q1",
        "q1-verify-allocation",
        "qblox-pre-emission-verification",
    ]


@pytest.mark.parametrize("enforce_allocation_invariants", [False, True])
def test_configured_q1_pipeline_threads_the_supplied_target_through_its_passes(
    enforce_allocation_invariants,
):
    target_data = replace(DEFAULT_QBLOX_TARGET, max_module_slot=30)

    pipeline = create_qblox_configured_q1_pipeline(
        _canonical_data(),
        target_data,
        enforce_allocation_invariants,
    )

    threaded = [
        pass_
        for pass_ in pipeline.passes
        if isinstance(
            pass_,
            QbloxHardwareBindingPass | Q1PulseLegalisationPass | LatchPendingParametersPass,
        )
    ]
    assert len(threaded) == 3
    assert all(pass_.target_data is target_data for pass_ in threaded)


class TestQ1PulseValidationPass:
    def _run(
        self, module: ModuleOp, target_data: QbloxTargetDescription = DEFAULT_QBLOX_TARGET
    ) -> None:
        Q1PulseValidationPass(target_data).apply(Context(), module)

    def test_accepts_integer_nanosecond_wait(self):
        freq, frame = _frame()
        time = ConstantOp(TimeAttr(5e3))
        wait = WaitOp(frame, time)
        self._run(_sequence_module(freq, frame, time, wait))

    def test_accepts_zero_wait_duration(self):
        freq, frame = _frame()
        zero_time = ConstantOp(TimeAttr(0.0))
        wait = WaitOp(frame, zero_time)
        self._run(_sequence_module(freq, frame, zero_time, wait))

    def test_rejects_non_integer_nanosecond_wait(self):
        freq, frame = _frame()
        bad_time = ConstantOp(TimeAttr(4_500))
        wait = WaitOp(frame, bad_time)
        with pytest.raises(
            PassFailedException, match="must be a whole number of nanoseconds"
        ):
            self._run(_sequence_module(freq, frame, bad_time, wait))

    def test_accepts_minimum_nanosecond_duration(self):
        freq, frame = _frame()
        time = ConstantOp(TimeAttr(4e3))
        wait = WaitOp(frame, time)
        self._run(_sequence_module(freq, frame, time, wait))

    @pytest.mark.parametrize("duration_ns", [1, 3])
    def test_rejects_wait_below_minimum_rt_duration(self, duration_ns):
        freq, frame = _frame()
        time = ConstantOp(TimeAttr(duration_ns * 1e3))
        wait = WaitOp(frame, time)

        with pytest.raises(
            PassFailedException,
            match="must be 0 or at least the 4 ns minimum RT duration",
        ):
            self._run(_sequence_module(freq, frame, time, wait))

    def test_rejects_wait_off_rt_resolution(self):
        freq, frame = _frame()
        time = ConstantOp(TimeAttr(5e3))
        wait = WaitOp(frame, time)
        target_data = replace(
            DEFAULT_QBLOX_TARGET,
            q1asm=replace(
                DEFAULT_QBLOX_TARGET.q1asm,
                rt_duration_resolution_ns=2,
                max_rt_duration_ns=65_534,
                max_wait_immediate_ns=65_534,
            ),
        )

        with pytest.raises(
            PassFailedException,
            match="must align to the 2 ns RT duration resolution",
        ):
            self._run(_sequence_module(freq, frame, time, wait), target_data)

    def test_accepts_five_nanosecond_wait(self):
        freq, frame = _frame()
        time = ConstantOp(TimeAttr(5e3))
        wait = WaitOp(frame, time)

        self._run(_sequence_module(freq, frame, time, wait))

    def test_rejects_sub_nanosecond_non_zero_duration(self):
        freq, frame = _frame()
        time = ConstantOp(TimeAttr(0.5e3))
        wait = WaitOp(frame, time)
        with pytest.raises(PassFailedException, match="smaller than one nanosecond"):
            self._run(_sequence_module(freq, frame, time, wait))

    def test_rejects_dynamic_wait_duration(self):
        freq, frame = _frame()
        dynamic_time = _DynamicTimeSourceOp()
        wait = WaitOp(frame, dynamic_time)
        with pytest.raises(PassFailedException, match="Dynamic pulse.wait"):
            self._run(_sequence_module(freq, frame, dynamic_time, wait))

    def test_accepts_square_waveform_at_minimum_width(self):
        self._run(_square_pulse_module(TimeAttr(4e3)))

    def test_accepts_square_waveform_on_one_nanosecond_grid(self):
        self._run(_square_pulse_module(TimeAttr(5e3)))

    def test_rejects_square_waveform_below_minimum_width(self):
        with pytest.raises(
            PassFailedException,
            match="pulse.square_waveform width must be at least 4 ns",
        ):
            self._run(_square_pulse_module(TimeAttr(3e3)))

    def test_rejects_large_square_waveform_width_off_nanosecond_boundary(self):
        width_ps = 9_007_199_254_744_001
        with pytest.raises(PassFailedException, match="nanosecond"):
            self._run(_square_pulse_module(TimeAttr(width_ps)))

    def test_rejects_square_waveform_width_off_rt_resolution(self):
        target_data = replace(
            DEFAULT_QBLOX_TARGET,
            q1asm=replace(
                DEFAULT_QBLOX_TARGET.q1asm,
                rt_duration_resolution_ns=2,
                max_rt_duration_ns=65_534,
                max_wait_immediate_ns=65_534,
            ),
        )

        with pytest.raises(
            PassFailedException,
            match=r"must align to the RT duration resolution \(2 ns\)",
        ):
            self._run(_square_pulse_module(TimeAttr(5e3)), target_data)

    def test_readout_square_waveform_uses_rt_duration_resolution(self):
        readout_data = replace(
            DEFAULT_QBLOX_TARGET.sequencer_spec(Q1SequencerType.readout),
            q1_core_clock_period_ns=8,
        )
        target_data = replace(
            DEFAULT_QBLOX_TARGET,
            sequencer_specs=frozendict(
                {
                    **DEFAULT_QBLOX_TARGET.sequencer_specs,
                    Q1SequencerType.readout: readout_data,
                }
            ),
        )
        module = _square_pulse_module(
            TimeAttr(12e3),
            module_kind=QbloxModuleKind.qrm,
            seq_idx=0,
        )

        self._run(module, target_data)

    @pytest.mark.parametrize("amplitude", [1.1, -1.1, 1.1j, -1.1j])
    def test_rejects_square_waveform_amplitude_outside_dac_range(
        self, amplitude: complex | float
    ):
        frequency, frame = _frame()
        width = ConstantOp(TimeAttr(8e3))
        amplitude_constant = ConstantOp(AmplitudeAttr(amplitude))
        waveform = SquareWaveformOp(width, amplitude_constant)
        pulse = PulseOp(frame, waveform)

        with pytest.raises(PassFailedException, match="must be within"):
            self._run(
                _sequence_module(
                    frequency,
                    frame,
                    width,
                    amplitude_constant,
                    waveform,
                    pulse,
                )
            )

    def test_rejects_dynamic_square_waveform_width_with_specific_diagnostic(self):
        frequency, frame = _frame()
        width = _DynamicTimeSourceOp()
        amplitude = ConstantOp(AmplitudeAttr(0.5))
        waveform = SquareWaveformOp(width, amplitude)
        pulse = PulseOp(frame, waveform)

        with pytest.raises(
            PassFailedException,
            match="Dynamic pulse.square_waveform width",
        ):
            self._run(
                _sequence_module(
                    frequency,
                    frame,
                    width,
                    amplitude,
                    waveform,
                    pulse,
                )
            )

    def test_reports_invalid_square_waveform_width_value_and_type(self):
        frequency, frame = _frame()
        width = ConstantOp(FrequencyAttr(8.0))
        amplitude = ConstantOp(AmplitudeAttr(0.5))
        waveform = SquareWaveformOp(width, amplitude)
        pulse = PulseOp(frame, waveform)

        with pytest.raises(
            PassFailedException,
            match=r"Got FrequencyAttr.*\(FrequencyAttr\)",
        ):
            self._run(
                _sequence_module(
                    frequency,
                    frame,
                    width,
                    amplitude,
                    waveform,
                    pulse,
                )
            )

    def test_rejects_dynamic_frame_frequency(self):
        @irdl_op_definition
        class _DynamicFreqSourceOp(IRDLOperation):
            name = "test.dynamic_freq_source_val"
            result = result_def(FrequencyType)

            def __init__(self):
                super().__init__(result_types=[FrequencyType()])

        dynamic_freq = _DynamicFreqSourceOp()
        frame = CreateFrameOp(dynamic_freq, StringAttr("q0/drive"))
        with pytest.raises(PassFailedException, match="Dynamic pulse.create_frame"):
            self._run(_sequence_module(dynamic_freq, frame))

    def test_rejects_dynamic_continuous_amplitude(self):
        frequency, frame = _frame()
        amplitude = _DynamicAmplitudeSourceOp()
        start = StartContinuousWaveformOp(frame, amplitude)
        with pytest.raises(
            PassFailedException, match="Dynamic pulse.start_continuous_waveform"
        ):
            self._run(_sequence_module(frequency, frame, amplitude, start))

    @pytest.mark.parametrize("amplitude_value", [math.inf, -math.inf, math.nan])
    def test_rejects_non_finite_continuous_amplitude(self, amplitude_value):
        frequency, frame = _frame()
        amplitude = ConstantOp(AmplitudeAttr(amplitude_value))
        start = StartContinuousWaveformOp(frame, amplitude)
        with pytest.raises(PassFailedException, match="amplitude must be finite"):
            self._run(_sequence_module(frequency, frame, amplitude, start))

    @pytest.mark.parametrize("phase_value", [math.inf, -math.inf, math.nan])
    def test_rejects_non_finite_phase_set(self, phase_value: float):
        freq, frame = _frame()
        phase = ConstantOp(PhaseAttr(phase_value))
        phase_set = PhaseSetOp(frame, phase)
        with pytest.raises(PassFailedException, match="phase must be finite"):
            self._run(_sequence_module(freq, frame, phase, phase_set))

    def test_accepts_zero_phase_set(self):
        freq, frame = _frame()
        phase = ConstantOp(PhaseAttr(0.0))
        phase_set = PhaseSetOp(frame, phase)
        self._run(_sequence_module(freq, frame, phase, phase_set))

    @pytest.mark.parametrize(
        "phase_value",
        [math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi, -math.pi / 6],
    )
    def test_accepts_valid_phase_set_constants(self, phase_value: float):
        freq, frame = _frame()
        phase = ConstantOp(PhaseAttr(phase_value))
        phase_set = PhaseSetOp(frame, phase)
        self._run(_sequence_module(freq, frame, phase, phase_set))

    @pytest.mark.parametrize("phase_value", [math.inf, -math.inf, math.nan])
    def test_rejects_non_finite_phase_shift(self, phase_value: float):
        freq, frame = _frame()
        phase = ConstantOp(PhaseAttr(phase_value))
        phase_shift = PhaseShiftOp(frame, phase)
        with pytest.raises(PassFailedException, match="phase must be finite"):
            self._run(_sequence_module(freq, frame, phase, phase_shift))

    def test_accepts_zero_phase_shift(self):
        freq, frame = _frame()
        phase = ConstantOp(PhaseAttr(0.0))
        phase_shift = PhaseShiftOp(frame, phase)
        self._run(_sequence_module(freq, frame, phase, phase_shift))

    @pytest.mark.parametrize(
        "phase_value",
        [math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi, -math.pi / 6],
    )
    def test_accepts_valid_phase_shift_constants(self, phase_value: float):
        freq, frame = _frame()
        phase = ConstantOp(PhaseAttr(phase_value))
        phase_shift = PhaseShiftOp(frame, phase)
        self._run(_sequence_module(freq, frame, phase, phase_shift))

    def test_rejects_dynamic_phase_set(self):
        freq, frame = _frame()
        dynamic_phase = _DynamicPhaseSourceOp()
        phase_set = PhaseSetOp(frame, dynamic_phase)
        with pytest.raises(PassFailedException, match="Dynamic pulse.phase_set"):
            self._run(_sequence_module(freq, frame, dynamic_phase, phase_set))

    def test_rejects_dynamic_phase_shift(self):
        freq, frame = _frame()
        dynamic_phase = _DynamicPhaseSourceOp()
        phase_shift = PhaseShiftOp(frame, dynamic_phase)
        with pytest.raises(PassFailedException, match="Dynamic pulse.phase_shift"):
            self._run(_sequence_module(freq, frame, dynamic_phase, phase_shift))


class TestQ1PulseLegalisationPass:
    def _run(self, module: ModuleOp) -> None:
        Q1PulseLegalisationPass().apply(Context(), module)

    def test_builds_its_patterns_from_the_supplied_target(self, mocker):
        target_data = replace(DEFAULT_QBLOX_TARGET, max_module_slot=30)
        factory = mocker.spy(passes_module, "create_pulse_to_q1_legalisation_patterns")

        Q1PulseLegalisationPass(target_data).apply(Context(), ModuleOp([]))

        factory.assert_called_once_with(target_data)

    def test_accepts_constant_phase(self):
        freq, frame = _frame()
        phase = ConstantOp(PhaseAttr(0.0))
        phase_set = PhaseSetOp(frame, phase)
        self._run(_sequence_module(freq, frame, phase, phase_set))

    def test_rejects_non_phase_constant_attribute(self):
        malformed_phase = ConstantOp(TimeAttr(0), result_type=PhaseType())
        freq, frame = _frame()
        phase_set = PhaseSetOp(frame, malformed_phase)
        with pytest.raises(
            PassFailedException, match="expects pulse.constant phase operand"
        ):
            self._run(_sequence_module(freq, frame, malformed_phase, phase_set))

    def test_rejects_dynamic_phase_set(self):
        """Dynamic phase has no runtime numeric conversion to Q1 NCO phase steps, so
        legalisation requires a constant phase operand rather than bridging it to a
        register."""
        freq, frame = _frame()
        dynamic_phase = _DynamicPhaseSourceOp()
        phase_set = PhaseSetOp(frame, dynamic_phase)
        module = _sequence_module(freq, frame, dynamic_phase, phase_set)
        with pytest.raises(PassFailedException, match="requires constant phase"):
            self._run(module)

    def test_rejects_dynamic_phase_shift(self):
        """Dynamic phase has no runtime numeric conversion to Q1 NCO phase steps, so
        legalisation requires a constant phase operand rather than bridging it to a
        register."""
        freq, frame = _frame()
        dynamic_phase = _DynamicPhaseSourceOp()
        phase_shift = PhaseShiftOp(frame, dynamic_phase)
        module = _sequence_module(freq, frame, dynamic_phase, phase_shift)
        with pytest.raises(PassFailedException, match="requires constant phase"):
            self._run(module)

    def test_passes_through_dynamic_frame_frequency(self):
        dynamic_freq = _DynamicFrequencySourceOp()
        frame = CreateFrameOp(dynamic_freq, StringAttr("q0/drive"))
        self._run(_sequence_module(dynamic_freq, frame))


@irdl_op_definition
class _DynamicIndexSourceOp(IRDLOperation):
    name = "test.dynamic_index_source"
    result = result_def(IndexType)

    def __init__(self):
        super().__init__(result_types=[IndexType()])


def _create_acquire_module(
    duration_ns,
    channel_id,
    repeats,
    weights: WeightsAttr | None = None,
    label: str | None = None,
    no_acquires: int = 1,
) -> ModuleOp:
    """Build a Pulse function with one ``pulse.acquire`` wrapped in ``repeats`` loops.

    :param duration_ns: The acquisition duration in nanoseconds.
    :param channel_id: The frame channel identifier.
    :param repeats: Trip counts for the enclosing ``scf.for`` loops, innermost first.
    :param weights: Optional integration weights for the acquisition.
    :param label: Optional label for the acquisition.
    :param no_acquires: Number of acquires.
    :returns: A module carrying the (possibly loop-nested) acquisition function.
    """
    freq, frame = _frame(channel_id)
    duration = ConstantOp(TimeAttr(duration_ns * 1e3))

    acquires = [
        AcquireOp(frame, duration, weights=weights, label=label) for _ in range(no_acquires)
    ]
    integrations = [IntegrateOp(acquire.acquisition_result) for acquire in acquires]
    ops = [freq, frame, duration, *acquires, *integrations]

    for repeat in repeats:
        ops.append(scf.YieldOp())

        start_op = ArithConstantOp.from_int_and_width(0, IndexType())
        stop_op = ArithConstantOp.from_int_and_width(repeat, IndexType())
        step_op = ArithConstantOp.from_int_and_width(1, IndexType())
        loop = scf.ForOp(
            start_op,
            stop_op,
            step_op,
            [],
            Block(ops=ops, arg_types=[IndexType()]),
        )
        ops = [start_op, stop_op, step_op, loop]

    return ModuleOp([func.FuncOp("main", ((), ()), Region(Block([*ops, func.ReturnOp()])))])


class TestQ1PreAcquireTransformationPass:
    @staticmethod
    def _pre_acquire_op(module: ModuleOp) -> PreQ1AcquireOp:
        [pre_acquire] = [op for op in module.walk() if isinstance(op, PreQ1AcquireOp)]
        return pre_acquire

    def test_replaces_acquire_with_pre_q1_acquire(self):
        module = _create_acquire_module(1000, "q0/readout", [])
        Q1PreAcquireTransformationPass().apply(Context(), module)
        ops = list(module.walk())
        assert not any(isinstance(op, AcquireOp) for op in ops)
        assert len([op for op in ops if isinstance(op, PreQ1AcquireOp)]) == 1

    def test_no_loop_sets_single_run_and_zero_store_index(self):
        module = _create_acquire_module(1000, "q0/readout", [])
        Q1PreAcquireTransformationPass().apply(Context(), module)
        pre_acquire = self._pre_acquire_op(module)
        assert pre_acquire.number_runs.data == 1
        assert isinstance(pre_acquire.store_idx.owner, ArithConstantOp)
        assert pre_acquire.store_idx.owner.value.value.data == 0

    def test_single_loop_uses_induction_variable_as_store_index(self):
        module = _create_acquire_module(1000, "q0/readout", [7])
        Q1PreAcquireTransformationPass().apply(Context(), module)
        pre_acquire = self._pre_acquire_op(module)
        assert pre_acquire.number_runs.data == 7
        # The single loop induction variable is used directly as the store index.
        assert isinstance(pre_acquire.store_idx, BlockArgument)
        assert pre_acquire.store_idx.type == IndexType()

    def test_nested_loops_multiply_run_count_and_store_index(self):
        module = _create_acquire_module(1000, "q0/readout", [5, 4])
        Q1PreAcquireTransformationPass().apply(Context(), module)
        pre_acquire = self._pre_acquire_op(module)
        assert pre_acquire.number_runs.data == 20
        # Nested induction variables are flattened by a Horner multiply-add step, so the
        # store index is produced by an AddiOp fed by the scaling MuliOp.
        add_op = pre_acquire.store_idx.owner
        assert isinstance(add_op, AddiOp)
        mul_op = add_op.lhs.owner
        assert isinstance(mul_op, MuliOp)
        # The outer index is scaled by the inner loop's trip count (5), not its own (4).
        assert isinstance(mul_op.rhs.owner, ArithConstantOp)
        assert mul_op.rhs.owner.value.value.data == 5

    def test_many_nested_loops(self):
        module = _create_acquire_module(1000, "q0/readout", [5, 4, 21, 8, 2])
        Q1PreAcquireTransformationPass().apply(Context(), module)
        pre_acquire = self._pre_acquire_op(module)
        assert pre_acquire.number_runs.data == 5 * 4 * 21 * 8 * 2

        muli_ops = [op for op in module.walk() if isinstance(op, MuliOp)]
        addi_ops = [op for op in module.walk() if isinstance(op, AddiOp)]
        # Each of the four inner loops contributes one Horner multiply-add step.
        assert len(muli_ops) == 4
        assert len(addi_ops) == 4

        # Each step is `acc = acc * r_j + i_j`: the AddiOp consumes its MuliOp, and each
        # subsequent MuliOp consumes the previous AddiOp, chaining outermost to innermost.
        for mul_op, add_op in zip(muli_ops, addi_ops, strict=False):
            assert add_op.lhs == mul_op.result
        for prev_add, next_mul in zip(addi_ops, muli_ops[1:], strict=False):
            assert next_mul.lhs == prev_add.result

        # The store index is the final AddiOp in the chain.
        assert pre_acquire.store_idx == addi_ops[-1].result

        # Each multiply scales the running index by the next (inner) loop's trip count.
        inner_trip_counts = [8, 21, 4, 5]
        for mul_op, trip in zip(muli_ops, inner_trip_counts, strict=False):
            assert isinstance(mul_op.rhs.owner, ArithConstantOp)
            assert mul_op.rhs.owner.value.value.data == trip

    def test_preserves_weights_and_label(self):
        weights = WeightsAttr([0.1 + 0j, 0.2 + 0.1j])
        module = _create_acquire_module(
            1000, "q0/readout", [], weights=weights, label="my_acquire"
        )
        Q1PreAcquireTransformationPass().apply(Context(), module)
        pre_acquire = self._pre_acquire_op(module)
        assert pre_acquire.weights == weights
        assert pre_acquire.label.data == "my_acquire"

    def test_preserves_acquire_duration_operand(self):
        module = _create_acquire_module(500, "q0/readout", [])
        Q1PreAcquireTransformationPass().apply(Context(), module)
        pre_acquire = self._pre_acquire_op(module)
        duration_attr = pre_acquire.duration.owner.fold()[0]
        assert duration_attr.value.data == 500_000

    def test_rejects_dynamic_loop_bounds(self):
        freq, frame = _frame("q0/readout")
        duration = ConstantOp(TimeAttr(1000_000))
        acquire = AcquireOp(frame, duration)
        yield_op = scf.YieldOp()
        body = Block(
            ops=[freq, frame, duration, acquire, yield_op],
            arg_types=[IndexType()],
        )
        start_op = ArithConstantOp.from_int_and_width(0, IndexType())
        dynamic_stop = _DynamicIndexSourceOp()
        step_op = ArithConstantOp.from_int_and_width(1, IndexType())
        loop = scf.ForOp(start_op, dynamic_stop, step_op, [], body)
        module = ModuleOp([start_op, dynamic_stop, step_op, loop])

        with pytest.raises(
            PassFailedException, match="Dynamic For loop bounds not currently supported"
        ):
            Q1PreAcquireTransformationPass().apply(Context(), module)

    def test_multi_acquires_on_same_channel(self):
        module = _create_acquire_module(1000, "q0/readout", [4, 8], no_acquires=3)
        Q1PreAcquireTransformationPass().apply(Context(), module)
        ops = list(module.walk())
        assert not any(isinstance(op, AcquireOp) for op in ops)
        assert len([op for op in ops if isinstance(op, PreQ1AcquireOp)]) == 3


class TestPreQ1AcquireOp:
    @staticmethod
    def _operands(
        channel_id: str = "q0/readout",
    ) -> tuple[CreateFrameOp, ConstantOp, ArithConstantOp]:
        _, frame = _frame(channel_id)
        duration = ConstantOp(TimeAttr(1000_000))
        store_idx = ArithConstantOp.from_int_and_width(0, IndexType())
        return frame, duration, store_idx

    def test_operands_and_results(self):
        frame, duration, store_idx = self._operands()
        op = PreQ1AcquireOp(
            frame=frame, duration=duration, store_idx=store_idx, number_runs=1
        )
        assert op.name == "pre_q1_pulse.acquire"
        assert list(op.operands) == [
            frame.results[0],
            duration.results[0],
            store_idx.result,
        ]
        assert isinstance(op.frame.type, FrameType)
        assert isinstance(op.store_idx.type, IndexType)
        assert isinstance(op.frame_result.type, FrameType)
        assert isinstance(op.acquisition_result.type, AcquisitionType)
        assert op.has_trait(AdvancesTimeTrait)

    def test_number_runs_from_int(self):
        frame, duration, store_idx = self._operands()
        op = PreQ1AcquireOp(
            frame=frame, duration=duration, store_idx=store_idx, number_runs=8
        )
        assert isinstance(op.number_runs, IntAttr)
        assert op.number_runs.data == 8

    def test_number_runs_from_int_attr(self):
        frame, duration, store_idx = self._operands()
        op = PreQ1AcquireOp(
            frame=frame, duration=duration, store_idx=store_idx, number_runs=IntAttr(3)
        )
        assert op.number_runs.data == 3

    def test_optional_attributes_default_to_none(self):
        frame, duration, store_idx = self._operands()
        op = PreQ1AcquireOp(
            frame=frame, duration=duration, store_idx=store_idx, number_runs=1
        )
        assert op.weights is None
        assert op.label is None

    def test_optional_attributes_are_stored(self):
        frame, duration, store_idx = self._operands()
        weights = WeightsAttr([0.25 + 0j, -0.5 + 0j])
        op = PreQ1AcquireOp(
            frame=frame,
            duration=duration,
            store_idx=store_idx,
            number_runs=1,
            weights=weights,
            label="readout_0",
        )
        assert op.weights == weights
        assert op.label.data == "readout_0"

    def test_label_accepts_string_attr(self):
        frame, duration, store_idx = self._operands()
        op = PreQ1AcquireOp(
            frame=frame,
            duration=duration,
            store_idx=store_idx,
            number_runs=1,
            label=StringAttr("labelled"),
        )
        assert op.label.data == "labelled"

    def test_is_printable(self):
        frame, duration, store_idx = self._operands()
        op = PreQ1AcquireOp(
            frame=frame, duration=duration, store_idx=store_idx, number_runs=1
        )
        module = ModuleOp([frame, duration, store_idx, op])
        stream = io.StringIO()
        Printer(stream=stream).print_op(module)
        assert "pre_q1_pulse.acquire" in stream.getvalue()


def test_bound_dead_frame_elimination_preserves_sequence_allocation():
    frequency, frame = _frame()
    sequence = SequenceOp("unused-channel", [frequency, frame, StopOp()])
    module = ModuleOp([sequence])

    BoundDeadFrameEliminationPass().apply(Context(), module)

    assert list(module.body.block.ops) == [sequence]
    assert not any(isinstance(op, CreateFrameOp) for op in sequence.walk())
    assert any(isinstance(op, ConstantOp) for op in sequence.walk())

    DeadCodeElimination().apply(Context(), module)

    assert not any(isinstance(op, ConstantOp) for op in sequence.walk())


def _upd_param(duration: int) -> UpdParamImmOp:
    return UpdParamImmOp(DurationImm(duration))


def _wait_sync() -> WaitSyncImmOp:
    return WaitSyncImmOp(DurationImm(4))


def _offset(value: int = 100) -> SetAwgOffsImmImmOp:
    return SetAwgOffsImmImmOp(SI16Imm(value), SI16Imm(0))


def _phase_shift() -> SetPhDeltaImmOp:
    return SetPhDeltaImmOp(NcoPhaseImm(1000))


class TestLatchPendingParametersPass:
    @staticmethod
    def _loop(*body_ops) -> list:
        bounds = [ArithConstantOp.from_int_and_width(v, IndexType()) for v in (0, 2, 1)]
        body = Block([*body_ops, scf.YieldOp()], arg_types=[IndexType()])
        return [*bounds, scf.ForOp(*bounds, [], body)]

    @staticmethod
    def _shot_loop(*body_ops) -> list:
        return TestLatchPendingParametersPass._loop(_wait_sync(), *body_ops)

    @staticmethod
    def _names(block: Block) -> list[str]:
        return [op.name.rsplit(".", 1)[-1] for op in block.ops]

    @staticmethod
    def _loop_body(sequence: SequenceOp) -> Block:
        return next(op for op in sequence.walk() if isinstance(op, scf.ForOp)).body.block

    def _run(self, *ops) -> SequenceOp:
        sequence = SequenceOp("q0_drive", [*ops, StopOp()])
        LatchPendingParametersPass().apply(Context(), ModuleOp([sequence]))
        return sequence

    @pytest.mark.parametrize("update", [_offset, _phase_shift], ids=["offset", "phase"])
    def test_latches_update_pending_at_sequence_end(self, update):
        sequence = self._run(_upd_param(8), update())

        assert self._names(sequence.body.block)[-2:] == ["upd_param", "stop"]
        assert sequence.body.block.last_op.prev_op.duration.data == (
            DEFAULT_QBLOX_TARGET.q1asm.min_rt_duration_ns
        )

    @pytest.mark.parametrize(
        "names",
        [
            pytest.param([], id="no-updates"),
            pytest.param(["upd_param"], id="latch-only"),
            pytest.param(["set_awg_offs", "upd_param"], id="update-already-latched"),
        ],
    )
    def test_leaves_sequence_without_pending_update_unchanged(self, names):
        builders = {"set_awg_offs": _offset, "upd_param": lambda: _upd_param(8)}

        sequence = self._run(*(builders[name]() for name in names))

        assert self._names(sequence.body.block) == [*names, "stop"]

    @pytest.mark.parametrize("update", [_offset, _phase_shift], ids=["offset", "phase"])
    def test_latches_update_pending_at_end_of_shot(self, update):
        sequence = self._run(*self._shot_loop(_upd_param(8), update()))

        assert self._names(self._loop_body(sequence))[-2:] == ["upd_param", "yield"]
        # The shot body's latch covers the sequence end too.
        assert self._names(sequence.body.block)[-2:] == ["for", "stop"]

    def test_latches_update_pending_before_shot_loop(self):
        sequence = self._run(_offset(), _upd_param(8), _offset(0), *self._shot_loop())

        names = self._names(sequence.body.block)
        assert names[names.index("for") - 1] == "upd_param"

    def test_latches_update_pending_before_wait_sync(self):
        sequence = self._run(_phase_shift(), _wait_sync())

        assert self._names(sequence.body.block) == [
            "set_ph_delta",
            "upd_param",
            "wait_sync",
            "stop",
        ]

    def test_latches_update_pending_before_register_wait_sync(self):
        duration = MoveImmRdOp(SU32Imm(8), IntRegisterType.unallocated())

        sequence = self._run(_offset(0), duration, WaitSyncRsOp(duration.rd))

        assert self._names(sequence.body.block) == [
            "set_awg_offs",
            "move",
            "upd_param",
            "wait_sync",
            "stop",
        ]

    def test_latches_update_pending_before_register_wait_sync_shot_loop(self):
        duration = MoveImmRdOp(SU32Imm(8), IntRegisterType.unallocated())

        sequence = self._run(
            duration, _offset(0), *self._loop(WaitSyncRsOp(duration.rd), _upd_param(8))
        )

        names = self._names(sequence.body.block)
        assert names[names.index("for") - 1] == "upd_param"

    def test_leaves_other_loop_bodies_for_the_next_timed_instruction(self):
        sequence = self._run(*self._loop(_upd_param(8), _phase_shift()), _upd_param(4))

        assert self._names(self._loop_body(sequence))[-2:] == ["set_ph_delta", "yield"]
        assert self._names(sequence.body.block)[-3:] == ["for", "upd_param", "stop"]

    def test_latches_update_left_pending_by_a_final_loop(self):
        sequence = self._run(*self._loop(_upd_param(8), _offset(0)))

        assert self._names(self._loop_body(sequence))[-2:] == ["set_awg_offs", "yield"]
        assert self._names(sequence.body.block)[-3:] == ["for", "upd_param", "stop"]

    def test_latches_once_before_stop_after_a_loop_ending_in_an_update(self):
        sequence = self._run(*self._loop(_upd_param(8), _phase_shift()))

        assert self._names(self._loop_body(sequence)) == [
            "upd_param",
            "set_ph_delta",
            "yield",
        ]
        assert self._names(sequence.body.block)[-3:] == ["for", "upd_param", "stop"]
        assert self._names(sequence.body.block).count("upd_param") == 1

    def test_looks_past_a_loop_that_neither_updates_nor_latches(self):
        sequence = self._run(_offset(), *self._loop(NopOp()))

        assert self._names(sequence.body.block)[-3:] == ["for", "upd_param", "stop"]


class TestPulseToQ1AcquireLowering:
    """Full-pipeline lowering of ``pulse.acquire`` to Q1 acquire instructions.

    The pipeline (``Q1PreAcquireTransformationPass`` -> ``Q1OutliningPass`` ->
    ``PulseToQ1LoweringPass``) is used to validate end-to-end acquire lowering.
    """

    @staticmethod
    def _lower(module: ModuleOp) -> SequenceOp:
        Q1PreAcquireTransformationPass().apply(Context(), module)
        Q1OutliningPass().apply(Context(), module)
        PulseToQ1LoweringPass().apply(Context(), module)
        [sequence] = list(module.body.block.ops)
        assert isinstance(sequence, SequenceOp)
        return sequence

    def test_lowers_to_unweighted_acquire(self):
        module = _create_acquire_module(1000, "q0/readout", [])
        sequence = self._lower(module)

        acquires = [op for op in sequence.walk() if isinstance(op, AcquireImmRsImmOp)]
        assert len(acquires) == 1
        acquire = acquires[0]
        assert not any(
            isinstance(op, AcquireWeightedImmRsRsRsImmOp) for op in sequence.walk()
        )
        assert isinstance(acquire.acq_idx, UI5Imm)
        assert acquire.acq_idx.data == 0
        assert isinstance(acquire.duration, DurationImm)
        assert acquire.duration.data == 1000
        # The bin index is supplied via a register materialised by a conversion cast.
        assert isinstance(acquire.bin_idx.type, IntRegisterType)
        assert isinstance(acquire.bin_idx.owner, UnrealizedConversionCastOp)

    def test_reconcile_unrealized_casts_removes_identity_bin_index_cast(self):
        """The index-to-Q1-register cast bridging an acquire's bin index becomes an identity
        cast once ``LowerArithIntegerConstantToMoveOp`` (applied inside
        ``PulseToQ1LoweringPass``) substitutes the constant store index with a
        ``q1.ir.move`` of the same unallocated register type.

        The upstream
        ``ReconcileUnrealizedCastsPass`` then removes it without any bespoke pass.
        """
        module = _create_acquire_module(1000, "q0/readout", [])
        sequence = self._lower(module)
        [acquire] = [op for op in sequence.walk() if isinstance(op, AcquireImmRsImmOp)]
        cast = acquire.bin_idx.owner
        assert isinstance(cast, UnrealizedConversionCastOp)
        assert cast.inputs.types == cast.outputs.types

        ReconcileUnrealizedCastsPass().apply(Context(), module)

        assert not any(isinstance(op, UnrealizedConversionCastOp) for op in sequence.walk())
        assert isinstance(acquire.bin_idx.owner, MoveImmRdOp)

    def test_unweighted_acquire_registers_acquisition(self):
        module = _create_acquire_module(1000, "q0/readout", [])
        sequence = self._lower(module)

        acquisitions = list(sequence.acquisitions)
        assert len(acquisitions) == 1
        assert acquisitions[0].acquisition_name.data == "q0_readout_0"
        assert acquisitions[0].index.data == 0
        assert acquisitions[0].num_bins.data == 1
        assert len(list(sequence.weights)) == 0

    def test_lowers_to_weighted_acquire(self):
        weights = WeightsAttr([0.1 + 0j, 0.2 + 0.1j, 0.3 + 0j])
        module = _create_acquire_module(1000, "q0/readout", [], weights=weights)
        sequence = self._lower(module)

        acquires = [
            op for op in sequence.walk() if isinstance(op, AcquireWeightedImmRsRsRsImmOp)
        ]
        assert len(acquires) == 1
        acquire = acquires[0]
        assert not any(isinstance(op, AcquireImmRsImmOp) for op in sequence.walk())
        assert acquire.acq_idx.data == 0
        assert acquire.duration.data == 1000
        # Real and imaginary integration weights are registered as two entries.
        assert len(list(sequence.weights)) == 2
        assert isinstance(acquire.bin_idx.type, IntRegisterType)
        assert isinstance(acquire.weight_idx0.type, IntRegisterType)
        assert isinstance(acquire.weight_idx1.type, IntRegisterType)

    def test_label_used_as_acquisition_name(self):
        module = _create_acquire_module(1000, "q0/readout", [], label="custom_acq")
        sequence = self._lower(module)

        acquisitions = list(sequence.acquisitions)
        assert len(acquisitions) == 1
        assert acquisitions[0].acquisition_name.data == "custom_acq"

    def test_loop_enclosed_acquire_outlining_succeeds(self):
        """Verify that a ``CreateFrameOp`` inside a loop is outlined without error."""
        module = _create_acquire_module(1000, "q0/readout", [1000])
        Q1PreAcquireTransformationPass().apply(Context(), module)
        Q1OutliningPass().apply(Context(), module)

        sequences = [op for op in module.body.block.ops if isinstance(op, SequenceOp)]
        assert len(sequences) == 1
