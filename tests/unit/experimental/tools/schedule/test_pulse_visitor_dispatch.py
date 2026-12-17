# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects import arith, scf
from xdsl.dialects.builtin import IndexType, ModuleOp, StringAttr
from xdsl.ir import Block, Operation

from qat.experimental.dialect.pulse.ir.attributes import (
    AmplitudeAttr,
    FrequencyAttr,
    PhaseAttr,
    SampledWaveformAttr,
    TimeAttr,
)
from qat.experimental.dialect.pulse.ir.interfaces import IsAnalyticalWaveformInterface
from qat.experimental.dialect.pulse.ir.ops import (
    AcquireOp,
    AddOp,
    ConstantOp,
    CreateFrameOp,
    MixOp,
    ParallelOp,
    PhaseOp,
    PhaseSetOp,
    PhaseShiftOp,
    PulseOp,
    SquareWaveformOp,
    StartContinuousWaveformOp,
    StopContinuousWaveformOp,
    SubOp,
    SynchronizeOp,
    WaitOp,
)
from qat.experimental.dialect.pulse.ir.schedule import (
    PulseScheduleVisitor,
    build_pulse_schedule,
)
from qat.experimental.dialect.pulse.ir.types import WaveformType
from qat.experimental.frontend.importer.pulse.builder import PulseKernelBuilder
from qat.experimental.tools.schedule import ScheduleTracker

from tests.unit.experimental.dialect.pulse.helpers import (
    build_readout_region,
    build_wait_region,
)


def test_pulse_schedule_visitor_dispatches_scheduling_operations(mocker):
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    schedule_visitor._scalar = lambda value: 1.0
    registry = PulseScheduleVisitor.__dict__["visit"].dispatcher.registry
    frame = object()
    phased_frame = object()
    waited_frame = object()
    acquired_frame = object()
    other_frame = object()
    synchronised_frame = object()

    registry[CreateFrameOp](
        schedule_visitor,
        SimpleNamespace(
            frequency=SimpleNamespace(),
            port=SimpleNamespace(data="q0"),
            result=frame,
        ),
    )
    registry[PhaseOp](
        schedule_visitor,
        SimpleNamespace(
            frame=frame,
            phase=SimpleNamespace(),
            result=phased_frame,
            name=PhaseSetOp.name,
        ),
    )
    registry[WaitOp](
        schedule_visitor,
        SimpleNamespace(
            frame=phased_frame,
            duration=SimpleNamespace(),
            result=waited_frame,
        ),
    )
    registry[AcquireOp](
        schedule_visitor,
        SimpleNamespace(
            frame=waited_frame,
            duration=SimpleNamespace(),
            label=None,
            frame_result=acquired_frame,
        ),
    )
    registry[CreateFrameOp](
        schedule_visitor,
        SimpleNamespace(
            frequency=SimpleNamespace(),
            port=SimpleNamespace(data="q1"),
            result=other_frame,
        ),
    )
    registry[SynchronizeOp](
        schedule_visitor,
        SimpleNamespace(
            frames=[acquired_frame, other_frame],
            results=[synchronised_frame, object()],
        ),
    )

    schedule_visitor._waveforms["waveform"] = (2.0, np.array([1.0 + 0.0j]))
    registry[PulseOp](
        schedule_visitor,
        SimpleNamespace(
            frame=synchronised_frame,
            waveform="waveform",
            result=object(),
        ),
    )

    assert schedule_tracker.timelines["q0"][-1].label == "pulse"
    assert schedule_tracker.timelines["q0"][-1].end == pytest.approx(4e-12)
    assert schedule_tracker.timelines["q0"][-1].unit == "s"
    assert [event.duration for event in schedule_tracker.timelines["q0"]] == (
        pytest.approx([1e-12, 1e-12, 2e-12])
    )
    assert schedule_tracker.timelines["q1"] == ()
    np.testing.assert_array_equal(
        schedule_tracker.timelines["q0"][0].signal,
        np.zeros(2),
    )


def test_pulse_schedule_visitor_preserves_acquisition_label():
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    schedule_visitor._scalar = lambda value: 2.0
    frame = object()
    registry = PulseScheduleVisitor.__dict__["visit"].dispatcher.registry
    registry[CreateFrameOp](
        schedule_visitor,
        SimpleNamespace(
            frequency=SimpleNamespace(),
            port=SimpleNamespace(data="q0"),
            result=frame,
        ),
    )

    registry[AcquireOp](
        schedule_visitor,
        SimpleNamespace(
            frame=frame,
            duration=SimpleNamespace(),
            label=SimpleNamespace(data="readout"),
            frame_result=object(),
        ),
    )

    assert schedule_tracker.records[0].label == "readout"


def test_pulse_schedule_visitor_configures_signal_metadata():
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(
        schedule_tracker,
        signal_unit="normalized amplitude",
        signal_limits=None,
    )
    schedule_visitor._scalar = lambda value: 1.0

    PulseScheduleVisitor.__dict__["visit"].dispatcher.registry[CreateFrameOp](
        schedule_visitor,
        SimpleNamespace(
            frequency=SimpleNamespace(),
            port=SimpleNamespace(data="q0"),
            result=object(),
        ),
    )

    resource = schedule_tracker.resource_info("q0")
    assert resource.signal_unit == "normalized amplitude"
    assert resource.signal_limits is None


def test_pulse_schedule_visitor_samples_analytical_waveforms(mocker):
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    schedule_visitor._scalar = lambda value: 1_000_000
    evaluate = mocker.patch(
        "qat.experimental.dialect.pulse.ir.schedule.evaluate_waveform",
        return_value=np.array([1.0 + 0.0j]),
    )
    shape = object()
    operation = SimpleNamespace(
        width=SimpleNamespace(),
        amplitude=SimpleNamespace(),
        result="waveform",
        name="test_waveform",
        build_shape=lambda: shape,
    )

    PulseScheduleVisitor.__dict__["visit"].dispatcher.registry[
        IsAnalyticalWaveformInterface
    ](schedule_visitor, operation)

    evaluate.assert_called_once_with(
        width=1_000_000,
        sample_time=1_000,
        shape=shape,
        amplitude=1_000_000,
    )
    assert schedule_visitor._waveforms["waveform"][0] == 1_000_000


@pytest.mark.parametrize(
    ("time_unit", "expected_duration"),
    [("s", 1e-6), ("ns", 1_000), ("ps", 1_000_000)],
)
def test_build_pulse_schedule_converts_analytical_duration(
    mocker, time_unit, expected_duration
):
    width = ConstantOp(TimeAttr(1_000_000))
    amplitude = ConstantOp(AmplitudeAttr(0.5))
    waveform = SquareWaveformOp(width, amplitude)
    frequency = ConstantOp(FrequencyAttr(0))
    frame = CreateFrameOp(frequency, StringAttr("drive"))
    module = ModuleOp(
        [width, amplitude, waveform, frequency, frame, PulseOp(frame, waveform)]
    )
    evaluate = mocker.patch(
        "qat.experimental.dialect.pulse.ir.schedule.evaluate_waveform",
        return_value=np.array([1.0 + 0.0j]),
    )

    schedule = build_pulse_schedule(
        module,
        **({} if time_unit == "s" else {"time_unit": time_unit}),
    )

    evaluate.assert_called_once()
    evaluated_width = evaluate.call_args.kwargs["width"]
    evaluated_sample_time = evaluate.call_args.kwargs["sample_time"]
    assert evaluated_width == 1_000_000
    assert evaluated_sample_time == 1_000
    assert schedule.records[0].duration == pytest.approx(expected_duration)
    assert schedule.records[0].unit == time_unit


def test_build_pulse_schedule_evaluates_one_microsecond_square_waveform():
    width = ConstantOp(TimeAttr(1_000_000))
    amplitude = ConstantOp(AmplitudeAttr(0.5))
    waveform = SquareWaveformOp(width, amplitude)
    frequency = ConstantOp(FrequencyAttr(0))
    frame = CreateFrameOp(frequency, StringAttr("drive"))
    module = ModuleOp(
        [width, amplitude, waveform, frequency, frame, PulseOp(frame, waveform)]
    )

    schedule = build_pulse_schedule(module)

    assert schedule.records[0].signal.size == 1_000
    assert schedule.records[0].duration == pytest.approx(1e-6)
    assert schedule.records[0].unit == "s"


@pytest.mark.parametrize(
    ("time_unit", "expected_duration"),
    [("s", 1e-6), ("ns", 1_000), ("ps", 1_000_000)],
)
def test_build_pulse_schedule_converts_sampled_duration(time_unit, expected_duration):
    waveform = ConstantOp(
        SampledWaveformAttr(
            np.ones(1_000),
            TimeAttr(1_000_000),
            TimeAttr(1_000),
        )
    )
    frequency = ConstantOp(FrequencyAttr(0))
    frame = CreateFrameOp(frequency, StringAttr("drive"))
    module = ModuleOp([waveform, frequency, frame, PulseOp(frame, waveform)])

    schedule = build_pulse_schedule(module, time_unit=time_unit)

    assert schedule.records[0].duration == pytest.approx(expected_duration)
    assert schedule.records[0].unit == time_unit


@pytest.mark.parametrize("sample_time_ps", [True, 1.5, 0, -1])
def test_pulse_schedule_visitor_rejects_invalid_sample_time(sample_time_ps):
    with pytest.raises(ValueError, match="positive integer.*picoseconds"):
        PulseScheduleVisitor(ScheduleTracker(), sample_time_ps=sample_time_ps)


def test_pulse_schedule_visitor_rejects_unsupported_time_unit():
    with pytest.raises(ValueError, match="Unsupported pulse schedule time unit"):
        PulseScheduleVisitor(ScheduleTracker(), time_unit="minute")


@pytest.mark.parametrize(
    ("width", "amplitude", "shape"),
    [
        (None, 1.0, object()),
        (2.0, None, object()),
        (2.0, 1.0, None),
    ],
)
def test_pulse_schedule_visitor_rejects_dynamic_analytical_waveforms(
    width, amplitude, shape
):
    schedule_visitor = PulseScheduleVisitor(ScheduleTracker())
    width_operand = object()
    amplitude_operand = object()
    values = {width_operand: width, amplitude_operand: amplitude}
    schedule_visitor._scalar = values.get
    operation = SimpleNamespace(
        width=width_operand,
        amplitude=amplitude_operand,
        result="waveform",
        name="test_waveform",
        build_shape=lambda: shape,
    )

    with pytest.raises(ValueError, match="requires static operands"):
        PulseScheduleVisitor.__dict__["visit"].dispatcher.registry[
            IsAnalyticalWaveformInterface
        ](schedule_visitor, operation)


def test_pulse_schedule_visitor_records_sampled_constants(mocker):
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    waveform = SampledWaveformAttr([1.0 + 0.0j], TimeAttr(1.0), TimeAttr(1.0))
    mocker.patch(
        "qat.experimental.dialect.pulse.ir.schedule.ConstantLike.get_constant_value",
        return_value=waveform,
    )

    PulseScheduleVisitor.__dict__["visit"].dispatcher.registry[ConstantOp](
        schedule_visitor, SimpleNamespace(result=object())
    )

    assert schedule_visitor._waveforms


@pytest.mark.parametrize(
    ("operation_type", "expected"),
    [
        (AddOp, np.array([4.0, 6.0])),
        (SubOp, np.array([-2.0, -2.0])),
        (MixOp, np.array([3.0, 8.0])),
    ],
)
def test_build_pulse_schedule_evaluates_static_waveform_expressions(
    operation_type, expected
):
    width = TimeAttr(2e3)
    sample_time = TimeAttr(1e3)
    lhs = ConstantOp(SampledWaveformAttr([1.0, 2.0], width, sample_time))
    rhs = ConstantOp(SampledWaveformAttr([3.0, 4.0], width, sample_time))
    if operation_type is MixOp:
        expression = operation_type(lhs, rhs)
    else:
        expression = operation_type(lhs, rhs, WaveformType())
    frequency = ConstantOp(FrequencyAttr(0.0))
    frame = CreateFrameOp(frequency, StringAttr("drive"))
    module = ModuleOp([lhs, rhs, expression, frequency, frame, PulseOp(frame, expression)])

    schedule = build_pulse_schedule(module)

    np.testing.assert_array_equal(schedule.records[0].signal, expected.astype(complex))


def test_build_pulse_schedule_preserves_carrier_metadata_without_modulating_envelope():
    width = TimeAttr(2e3)
    sample_time = TimeAttr(1e3)
    waveform = ConstantOp(SampledWaveformAttr([1.0, 1.0], width, sample_time))
    frequency = ConstantOp(FrequencyAttr(4.9e9))
    frame = CreateFrameOp(frequency, StringAttr("drive"))
    phase = ConstantOp(PhaseAttr(np.pi / 2))
    phased_frame = PhaseSetOp(frame, phase)
    module = ModuleOp(
        [
            waveform,
            frequency,
            frame,
            phase,
            phased_frame,
            PulseOp(phased_frame, waveform),
        ]
    )

    schedule = build_pulse_schedule(module)

    event = schedule.records[0]
    assert event.frequency == 4.9e9
    assert event.phase == pytest.approx(np.pi / 2)
    assert not event.frequency_modulates_signal
    np.testing.assert_allclose(event.signal, [1.0j, 1.0j], atol=1e-12)


def test_build_pulse_schedule_visualises_one_shot_without_mutating_loop():
    kernel = (
        PulseKernelBuilder("test", shots=2)
        .create_frame("drive", 4.9e9, "drive")
        .create_custom_waveform("waveform", [1.0, 0.5], 2e-9)
        .pulse("drive", "waveform")
        .finalize()
    )
    module = ModuleOp([kernel])
    loop = next(op for op in kernel.body.block.ops if isinstance(op, scf.ForOp))
    original_body = tuple(loop.body.block.ops)

    schedule = build_pulse_schedule(module)

    assert [event.label for event in schedule.records] == ["pulse"]
    np.testing.assert_allclose(schedule.records[0].signal, [1.0, 0.5])
    assert tuple(loop.body.block.ops) == original_body
    assert loop.parent is kernel.body.block


def test_build_pulse_schedule_rejects_nested_control_flow():
    index_type = IndexType()
    lower = arith.ConstantOp.from_int_and_width(0, index_type)
    upper = arith.ConstantOp.from_int_and_width(2, index_type)
    step = arith.ConstantOp.from_int_and_width(1, index_type)
    nested_loop = scf.ForOp(
        lower,
        upper,
        step,
        [],
        Block(ops=[scf.YieldOp()], arg_types=[index_type]),
    )
    loop = scf.ForOp(
        lower,
        upper,
        step,
        [],
        Block(ops=[nested_loop, scf.YieldOp()], arg_types=[index_type]),
    )

    with pytest.raises(ValueError, match="nested control flow"):
        build_pulse_schedule(ModuleOp([lower, upper, step, loop]))


def test_pulse_schedule_visitor_rejects_incomplete_waveform_expressions():
    visitor = PulseScheduleVisitor(ScheduleTracker())
    operation = SimpleNamespace(
        lhs=object(),
        rhs=object(),
        result=object(),
        name=MixOp.name,
        py_operation=np.multiply,
    )

    with pytest.raises(ValueError, match="requires static operands"):
        PulseScheduleVisitor.__dict__["visit"].dispatcher.registry[MixOp](
            visitor, operation
        )


def test_pulse_schedule_visitor_rejects_mismatched_waveform_expressions():
    visitor = PulseScheduleVisitor(ScheduleTracker())
    lhs, rhs = object(), object()
    visitor._waveforms[lhs] = (1e-9, np.array([1.0]))
    visitor._waveforms[rhs] = (2e-9, np.array([1.0, 2.0]))
    operation = SimpleNamespace(
        lhs=lhs,
        rhs=rhs,
        result=object(),
        name=AddOp.name,
        py_operation=np.add,
    )

    with pytest.raises(ValueError, match="requires matching operands"):
        PulseScheduleVisitor.__dict__["visit"].dispatcher.registry[AddOp](
            visitor, operation
        )


def test_pulse_schedule_visitor_ignores_non_waveform_constants(mocker):
    schedule_visitor = PulseScheduleVisitor(ScheduleTracker())
    mocker.patch(
        "qat.experimental.dialect.pulse.ir.schedule.ConstantLike.get_constant_value",
        return_value=object(),
    )

    PulseScheduleVisitor.__dict__["visit"].dispatcher.registry[ConstantOp](
        schedule_visitor, SimpleNamespace(result=object())
    )

    assert schedule_visitor._waveforms == {}


@pytest.mark.parametrize(
    ("operation_type", "operation", "message"),
    [
        (
            CreateFrameOp,
            SimpleNamespace(frequency=object(), port=SimpleNamespace(data="q0")),
            "frequency must be statically known",
        ),
        (
            PhaseOp,
            SimpleNamespace(
                frame=SimpleNamespace(
                    type=SimpleNamespace(port=SimpleNamespace(data="q0"))
                ),
                phase=object(),
                name="pulse.phase",
            ),
            "requires a static phase",
        ),
        (
            WaitOp,
            SimpleNamespace(
                frame=SimpleNamespace(
                    type=SimpleNamespace(port=SimpleNamespace(data="q0"))
                ),
                duration=object(),
            ),
            "duration must be statically known",
        ),
        (
            AcquireOp,
            SimpleNamespace(
                frame=SimpleNamespace(
                    type=SimpleNamespace(port=SimpleNamespace(data="q0"))
                ),
                duration=object(),
                label=None,
            ),
            "duration must be statically known",
        ),
    ],
)
def test_pulse_schedule_visitor_rejects_dynamic_operations(
    operation_type, operation, message
):
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    schedule_visitor._scalar = lambda value: None
    registry = PulseScheduleVisitor.__dict__["visit"].dispatcher.registry

    with pytest.raises(ValueError, match=message):
        registry[operation_type](schedule_visitor, operation)


def test_pulse_schedule_visitor_rejects_unknown_waveform():
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    frame = object()
    registry = PulseScheduleVisitor.__dict__["visit"].dispatcher.registry
    schedule_visitor._scalar = lambda value: 1.0
    registry[CreateFrameOp](
        schedule_visitor,
        SimpleNamespace(
            frequency=SimpleNamespace(),
            port=SimpleNamespace(data="q0"),
            result=frame,
        ),
    )

    with pytest.raises(ValueError, match="must be visited before"):
        registry[PulseOp](
            schedule_visitor,
            SimpleNamespace(frame=frame, waveform="missing", result=object()),
        )


def test_pulse_schedule_visitor_tracks_frame_ssa_lineage_and_phase_semantics():
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    registry = PulseScheduleVisitor.__dict__["visit"].dispatcher.registry
    frequency, set_phase, shift_phase, duration = (object() for _ in range(4))
    values = {
        frequency: 5e9,
        set_phase: np.pi / 2,
        shift_phase: np.pi / 4,
        duration: 1_000,
    }
    schedule_visitor._scalar = values.get
    initial_frame, set_frame, shifted_frame = (object() for _ in range(3))

    registry[CreateFrameOp](
        schedule_visitor,
        SimpleNamespace(
            frequency=frequency,
            port=SimpleNamespace(data="drive"),
            result=initial_frame,
        ),
    )
    registry[PhaseOp](
        schedule_visitor,
        SimpleNamespace(
            frame=initial_frame,
            phase=set_phase,
            result=set_frame,
            name=PhaseSetOp.name,
        ),
    )
    registry[PhaseOp](
        schedule_visitor,
        SimpleNamespace(
            frame=set_frame,
            phase=shift_phase,
            result=shifted_frame,
            name=PhaseShiftOp.name,
        ),
    )
    registry[WaitOp](
        schedule_visitor,
        SimpleNamespace(frame=shifted_frame, duration=duration, result=object()),
    )

    event = schedule_tracker.timelines["drive"][0]
    assert event.frequency == 5e9
    assert event.phase == pytest.approx(3 * np.pi / 4)


def test_pulse_operations_propagate_real_frame_ssa_values():
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    frequency = ConstantOp(FrequencyAttr(5e9))
    initial_frame = CreateFrameOp(frequency, StringAttr("drive"))
    set_phase = PhaseSetOp(initial_frame, ConstantOp(PhaseAttr(np.pi / 2)))
    shift_phase = PhaseShiftOp(set_phase, ConstantOp(PhaseAttr(np.pi / 4)))
    wait = WaitOp(shift_phase, ConstantOp(TimeAttr(1_000)))

    for operation in (initial_frame, set_phase, shift_phase, wait):
        operation.accept(schedule_visitor)

    event = schedule_tracker.timelines["drive"][0]
    assert event.frequency == 5e9
    assert event.phase == pytest.approx(3 * np.pi / 4)


def test_pulse_schedule_visitor_tracks_frames_independently_on_the_same_port():
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    schedule_visitor._scalar = lambda value: 1.0
    registry = PulseScheduleVisitor.__dict__["visit"].dispatcher.registry
    first_frame, second_frame = object(), object()

    for frame in (first_frame, second_frame):
        registry[CreateFrameOp](
            schedule_visitor,
            SimpleNamespace(
                frequency=object(),
                port=SimpleNamespace(data="drive"),
                result=frame,
            ),
        )
        registry[WaitOp](
            schedule_visitor,
            SimpleNamespace(frame=frame, duration=object(), result=object()),
        )

    assert schedule_tracker.resources == ("drive", "drive [2]")
    assert [len(events) for events in schedule_tracker.timelines.values()] == [1, 1]


def test_pulse_schedule_visitor_treats_synchronisation_as_lineage_only():
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    schedule_visitor._scalar = lambda value: 1.0
    registry = PulseScheduleVisitor.__dict__["visit"].dispatcher.registry
    first_frame, second_frame = object(), object()
    first_result, second_result = object(), object()

    for port, frame in (("first", first_frame), ("second", second_frame)):
        registry[CreateFrameOp](
            schedule_visitor,
            SimpleNamespace(
                frequency=object(),
                port=SimpleNamespace(data=port),
                result=frame,
            ),
        )
    registry[SynchronizeOp](
        schedule_visitor,
        SimpleNamespace(
            frames=[first_frame, second_frame],
            results=[first_result, second_result],
        ),
    )
    registry[WaitOp](
        schedule_visitor,
        SimpleNamespace(frame=second_result, duration=object(), result=object()),
    )

    assert schedule_tracker.timelines["first"] == ()
    assert schedule_tracker.timelines["second"][0].label == "wait"


def test_pulse_schedule_visitor_rejects_unknown_frame_ssa_value():
    schedule_visitor = PulseScheduleVisitor(ScheduleTracker())
    schedule_visitor._scalar = lambda value: 1.0

    with pytest.raises(ValueError, match="frame must be visited"):
        PulseScheduleVisitor.__dict__["visit"].dispatcher.registry[WaitOp](
            schedule_visitor,
            SimpleNamespace(frame=object(), duration=object(), result=object()),
        )


@pytest.mark.parametrize(
    ("time_unit", "expected_duration"),
    [("s", 4e-9), ("ns", 4), ("ps", 4_000)],
)
def test_pulse_schedule_visitor_plots_continuous_waveforms_during_timed_ops(
    time_unit, expected_duration
):
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(
        schedule_tracker,
        sample_time_ps=1_000,
        time_unit=time_unit,
    )
    registry = PulseScheduleVisitor.__dict__["visit"].dispatcher.registry
    frequency, amplitude, duration = object(), object(), object()
    values = {
        frequency: 0,
        amplitude: 2.0,
        duration: 4_000,
    }
    schedule_visitor._scalar = values.get
    initial_frame, started_frame, waited_frame = (object() for _ in range(3))

    registry[CreateFrameOp](
        schedule_visitor,
        SimpleNamespace(
            frequency=frequency,
            port=SimpleNamespace(data="drive"),
            result=initial_frame,
        ),
    )
    registry[StartContinuousWaveformOp](
        schedule_visitor,
        SimpleNamespace(
            frame=initial_frame,
            amplitude=amplitude,
            result=started_frame,
        ),
    )
    registry[WaitOp](
        schedule_visitor,
        SimpleNamespace(frame=started_frame, duration=duration, result=waited_frame),
    )
    registry[StopContinuousWaveformOp](
        schedule_visitor,
        SimpleNamespace(frame=waited_frame, result=object()),
    )

    start, wait, stop = schedule_tracker.timelines["drive"]
    assert start.label == "start continuous waveform"
    assert wait.duration == pytest.approx(expected_duration)
    assert wait.unit == time_unit
    np.testing.assert_allclose(wait.signal, [2.0] * 4)
    assert stop.label == "stop continuous waveform"


def test_pulse_schedule_visitor_rejects_dynamic_continuous_waveform_amplitude():
    schedule_tracker = ScheduleTracker()
    schedule_visitor = PulseScheduleVisitor(schedule_tracker)
    registry = PulseScheduleVisitor.__dict__["visit"].dispatcher.registry
    frame = object()
    schedule_visitor._scalar = lambda value: 1.0
    registry[CreateFrameOp](
        schedule_visitor,
        SimpleNamespace(
            frequency=object(),
            port=SimpleNamespace(data="drive"),
            result=frame,
        ),
    )
    schedule_visitor._scalar = lambda value: None

    with pytest.raises(ValueError, match="amplitude must be statically known"):
        registry[StartContinuousWaveformOp](
            schedule_visitor,
            SimpleNamespace(frame=frame, amplitude=object(), result=object()),
        )


def test_pulse_schedule_visitor_rejects_unsupported_operation():
    schedule_visitor = PulseScheduleVisitor(ScheduleTracker())

    with pytest.raises(NotImplementedError, match="does not support"):
        schedule_visitor.visit(object())  # type: ignore[arg-type]


def test_pulse_schedule_visitor_extracts_static_scalar(mocker):
    mocker.patch(
        "qat.experimental.dialect.pulse.ir.schedule.ConstantLike.get_constant_value",
        return_value=SimpleNamespace(literal_value=2.5),
    )

    assert PulseScheduleVisitor._scalar(object()) == 2.5


def test_pulse_schedule_visitor_returns_none_for_dynamic_scalar(mocker):
    mocker.patch(
        "qat.experimental.dialect.pulse.ir.schedule.ConstantLike.get_constant_value",
        return_value=object(),
    )

    assert PulseScheduleVisitor._scalar(object()) is None


def _readout_schedule_ops(
    pulse_width: int, delay: int, acquire_duration: int
) -> tuple[list[Operation], ParallelOp]:
    """Builds a frame that waits 80 ns, then plays a read-out region, then waits 40 ns."""

    frequency = ConstantOp(FrequencyAttr(6.8e9))
    frame = CreateFrameOp(frequency, StringAttr("q0_measure"))
    width = ConstantOp(TimeAttr(pulse_width))
    amplitude = ConstantOp(AmplitudeAttr(0.5))
    waveform = SquareWaveformOp(width, amplitude)
    lead = ConstantOp(TimeAttr(80_000))
    delay_op = ConstantOp(TimeAttr(delay))
    duration_op = ConstantOp(TimeAttr(acquire_duration))
    tail = ConstantOp(TimeAttr(40_000))
    lead_wait = WaitOp(frame.result, lead.result)
    parallel = build_readout_region(
        lead_wait.result, waveform.result, delay_op.result, duration_op.result, False
    )
    tail_wait = WaitOp(parallel.frame_result, tail.result)
    ops = [frequency, frame, width, amplitude, waveform, lead, delay_op, duration_op, tail]
    return [*ops, lead_wait, parallel, tail_wait], parallel


def _intervals(schedule: ScheduleTracker, label: str) -> list[tuple[float, float]]:
    """Returns the (start, end) of every event with ``label``, in the tracker's time
    unit."""

    return [(event.start, event.end) for event in schedule.records if event.label == label]


def test_build_pulse_schedule_places_readout_lanes_from_region_start():
    """The pulse starts at the region's start, and the acquisition starts after the wait on
    its lane.

    Both lanes are on the frame's own row.
    """

    ops, _ = _readout_schedule_ops(1_600_000, 240_000, 1_360_000)

    schedule = build_pulse_schedule(ModuleOp(ops), time_unit="ns")

    assert schedule.resources == ("q0_measure",)
    np.testing.assert_allclose(_intervals(schedule, "pulse"), [(80, 1_680)])
    np.testing.assert_allclose(_intervals(schedule, "acquire"), [(320, 1_680)])


@pytest.mark.parametrize(
    "pulse_width, acquire_duration, longest_lane",
    [(1_600_000, 1_000_000, 1_600), (800_000, 1_360_000, 1_600)],
    ids=["pulse-lane-longest", "acquire-lane-longest"],
)
def test_build_pulse_schedule_resumes_frame_after_longest_lane(
    pulse_width, acquire_duration, longest_lane
):
    """The next event on the frame starts at the end of the longest lane."""

    ops, _ = _readout_schedule_ops(pulse_width, 240_000, acquire_duration)

    schedule = build_pulse_schedule(ModuleOp(ops), time_unit="ns")

    tail_wait = schedule.timelines["q0_measure"][-1]
    assert tail_wait.label == "wait"
    assert tail_wait.start == pytest.approx(80 + longest_lane)
    assert tail_wait.end == pytest.approx(80 + longest_lane + 40)


def test_build_pulse_schedule_readout_region_matches_two_frame_readout():
    """A read-out region gives each pulse and acquisition the same times as the same read-
    out played on two frames of one port."""

    region_ops, _ = _readout_schedule_ops(1_600_000, 240_000, 1_360_000)

    frequency = ConstantOp(FrequencyAttr(6.8e9))
    pulse_frame = CreateFrameOp(frequency, StringAttr("q0_measure"))
    acquire_frame = CreateFrameOp(frequency, StringAttr("q0_measure"))
    width = ConstantOp(TimeAttr(1_600_000))
    amplitude = ConstantOp(AmplitudeAttr(0.5))
    waveform = SquareWaveformOp(width, amplitude)
    lead = ConstantOp(TimeAttr(80_000))
    delay = ConstantOp(TimeAttr(240_000))
    duration = ConstantOp(TimeAttr(1_360_000))
    pulse_lead = WaitOp(pulse_frame, lead)
    acquire_lead = WaitOp(acquire_frame, lead)
    pulse = PulseOp(pulse_lead, waveform)
    acquire_wait = WaitOp(acquire_lead, delay)
    acquire = AcquireOp(acquire_wait, duration)
    two_frame_ops = [
        frequency,
        pulse_frame,
        acquire_frame,
        width,
        amplitude,
        waveform,
        lead,
        delay,
        duration,
        pulse_lead,
        acquire_lead,
        pulse,
        acquire_wait,
        acquire,
    ]

    region_schedule = build_pulse_schedule(ModuleOp(region_ops), time_unit="ns")
    two_frame_schedule = build_pulse_schedule(ModuleOp(two_frame_ops), time_unit="ns")

    for label in ("pulse", "acquire"):
        np.testing.assert_allclose(
            _intervals(region_schedule, label), _intervals(two_frame_schedule, label)
        )


def test_build_pulse_schedule_accepts_readout_region_in_shot_loop():
    """A read-out region in the shot loop's body is not treated as nested control flow."""

    ops, parallel = _readout_schedule_ops(1_600_000, 240_000, 1_360_000)
    index_type = IndexType()
    lower = arith.ConstantOp.from_int_and_width(0, index_type)
    upper = arith.ConstantOp.from_int_and_width(2, index_type)
    step = arith.ConstantOp.from_int_and_width(1, index_type)
    *setup, lead_wait, _, tail_wait = ops
    loop = scf.ForOp(
        lower,
        upper,
        step,
        [],
        Block(ops=[lead_wait, parallel, tail_wait, scf.YieldOp()], arg_types=[index_type]),
    )

    schedule = build_pulse_schedule(
        ModuleOp([*setup, lower, upper, step, loop]), time_unit="ns"
    )

    np.testing.assert_allclose(_intervals(schedule, "pulse"), [(80, 1_680)])
    np.testing.assert_allclose(_intervals(schedule, "acquire"), [(320, 1_680)])


def test_build_pulse_schedule_still_rejects_two_top_level_loops():
    """Allowing read-out regions does not let other region operations through."""

    index_type = IndexType()
    lower = arith.ConstantOp.from_int_and_width(0, index_type)
    upper = arith.ConstantOp.from_int_and_width(2, index_type)
    step = arith.ConstantOp.from_int_and_width(1, index_type)
    loops = [
        scf.ForOp(
            lower, upper, step, [], Block(ops=[scf.YieldOp()], arg_types=[index_type])
        )
        for _ in range(2)
    ]

    with pytest.raises(ValueError, match="only one top-level static scf.for"):
        build_pulse_schedule(ModuleOp([lower, upper, step, *loops]))


@pytest.mark.parametrize(
    "num_lanes, waits, region_waits, resume_at",
    [
        (
            2,
            [(0, 1_000), (1, 300), (0, 400), (1, 500)],
            [(0, 1), (0, 0.3), (1, 1.4), (0.3, 0.8)],
            1.4,
        ),
        (2, [(0, 700)], [(0, 0.7)], 0.7),
        (1, [(0, 300), (0, 400)], [(0, 0.3), (0.3, 0.7)], 0.7),
        (2, [], [], 0),
    ],
    ids=["interleaved-lanes", "empty-lane", "one-lane", "all-lanes-empty"],
)
def test_build_pulse_schedule_tracks_each_lane_separately(
    num_lanes, waits, region_waits, resume_at
):
    """Each lane's ops follow on from that lane's previous op, even when lanes interleave in
    block order, and the frame resumes at the end of the longest lane."""

    frequency = ConstantOp(FrequencyAttr(6.8e9))
    frame = CreateFrameOp(frequency, StringAttr("q0_measure"))
    region_ops, parallel = build_wait_region(frame.result, num_lanes, waits)
    tail = ConstantOp(TimeAttr(40_000))
    tail_wait = WaitOp(parallel.frame_result, tail.result)

    schedule = build_pulse_schedule(
        ModuleOp([frequency, frame, *region_ops, tail, tail_wait]), time_unit="ns"
    )

    *lane_waits, resumed = _intervals(schedule, "wait")
    np.testing.assert_allclose(
        np.reshape(lane_waits, (-1, 2)), np.reshape(region_waits, (-1, 2))
    )
    np.testing.assert_allclose(resumed, (resume_at, resume_at + 40))
