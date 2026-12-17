# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Pulse operation visitor for the generic schedule ledger."""

from __future__ import annotations

from functools import singledispatchmethod
from numbers import Integral

import numpy as np
from xdsl.dialects import arith, scf
from xdsl.dialects.builtin import ModuleOp
from xdsl.ir import Block, Operation, SSAValue
from xdsl.traits import ConstantLike

from qat.experimental.dialect.pulse.ir.attributes import SampledWaveformAttr
from qat.experimental.dialect.pulse.ir.interfaces import (
    IsAnalyticalWaveformInterface,
    PulseOperationInterface,
)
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
    StartContinuousWaveformOp,
    StopContinuousWaveformOp,
    SubOp,
    SynchronizeOp,
    WaitOp,
    YieldOp,
)
from qat.experimental.dialect.pulse.ir.types import WaveformType
from qat.experimental.tools.schedule import (
    SECONDS_PER_TIME_UNIT,
    ResourceKind,
    ScheduleTracker,
)
from qat.experimental.waveforms.evaluate import evaluate_waveform


class PulseScheduleVisitor:
    """Translate statically scheduled Pulse operations into ledger updates.

    Pulse IR and waveform evaluation use integer picoseconds. Schedule tracker records use
    the configurable ``time_unit``.
    """

    def __init__(
        self,
        tracker: ScheduleTracker,
        sample_time_ps: int = 1_000,
        time_unit: str = "s",
        signal_unit: str = "DAC/ADC range",
        signal_limits: tuple[float, float] | None = (-1.0, 1.0),
    ) -> None:
        if (
            isinstance(sample_time_ps, bool)
            or not isinstance(sample_time_ps, Integral)
            or sample_time_ps <= 0
        ):
            raise ValueError(
                "Pulse waveform sample time must be a positive integer number of "
                "picoseconds."
            )
        try:
            self._picoseconds_per_schedule_unit = round(
                SECONDS_PER_TIME_UNIT[time_unit] * 1e12
            )
        except KeyError as error:
            raise ValueError(
                f"Unsupported pulse schedule time unit {time_unit!r}"
            ) from error
        self.tracker = tracker
        self.sample_time_ps = int(sample_time_ps)
        self.time_unit = time_unit
        self.signal_unit = signal_unit
        self.signal_limits = signal_limits
        self._waveforms: dict[SSAValue, tuple[int, np.ndarray]] = {}
        self._frames: dict[SSAValue, str] = {}
        self._port_frame_counts: dict[str, int] = {}
        self._continuous_amplitudes: dict[str, complex | None] = {}

    @singledispatchmethod
    def visit(self, operation: Operation) -> None:
        raise NotImplementedError(
            f"Pulse schedule visitor does not support {type(operation).__name__}"
        )

    @visit.register
    def _(self, operation: ConstantOp) -> None:
        value = ConstantLike.get_constant_value(operation.result)
        if isinstance(value, SampledWaveformAttr):
            self._waveforms[operation.result] = (
                value.width.literal_value,
                value.literal_value,
            )

    @visit.register
    def _(self, operation: IsAnalyticalWaveformInterface) -> None:
        width = self._scalar(operation.width)
        amplitude = self._scalar(operation.amplitude)
        shape = operation.build_shape()
        if width is None or amplitude is None or shape is None:
            raise ValueError(f"Pulse waveform {operation.name} requires static operands")
        samples = evaluate_waveform(
            width=width,
            sample_time=self.sample_time_ps,
            shape=shape,
            amplitude=amplitude,
        )
        self._waveforms[operation.result] = (width, samples)

    @visit.register(AddOp)
    @visit.register(SubOp)
    @visit.register(MixOp)
    def _(self, operation: AddOp | SubOp | MixOp) -> None:
        try:
            lhs_width, lhs_samples = self._waveforms[operation.lhs]
            rhs_width, rhs_samples = self._waveforms[operation.rhs]
        except KeyError as error:
            raise ValueError(
                f"Pulse waveform expression {operation.name} requires static operands"
            ) from error
        if (
            not np.isclose(lhs_width, rhs_width, rtol=1e-12, atol=0.0)
            or lhs_samples.shape != rhs_samples.shape
        ):
            raise ValueError(
                f"Pulse waveform expression {operation.name} requires matching operands"
            )
        self._waveforms[operation.result] = (
            lhs_width,
            np.asarray(operation.py_operation(lhs_samples, rhs_samples), dtype=complex),
        )

    @visit.register
    def _(self, operation: CreateFrameOp) -> None:
        frequency = self._scalar(operation.frequency)
        if frequency is None:
            raise ValueError("Pulse frame frequency must be statically known")
        port = operation.port.data
        frame_count = self._port_frame_counts.get(port, 0) + 1
        self._port_frame_counts[port] = frame_count
        resource = port if frame_count == 1 else f"{port} [{frame_count}]"
        self.tracker.resource(
            resource,
            ResourceKind.FRAME,
            self.time_unit,
            signal_unit=self.signal_unit,
            signal_limits=self.signal_limits,
            frequency_modulates_signal=False,
        ).set_frequency(frequency)
        self._frames[operation.result] = resource
        self._continuous_amplitudes[resource] = None

    @visit.register
    def _(self, operation: PhaseOp) -> None:
        phase = self._scalar(operation.phase)
        if phase is None:
            raise ValueError(f"{operation.name} requires a static phase")
        resource = self._select_frame(operation.frame)
        if operation.name == PhaseShiftOp.name:
            self.tracker.shift_phase(phase)
        elif operation.name == PhaseSetOp.name:
            self.tracker.set_phase(phase)
        else:
            raise NotImplementedError(f"Unsupported Pulse phase operation {operation.name}")
        self._frames[operation.result] = resource

    @visit.register
    def _(self, operation: WaitOp) -> None:
        duration = self._scalar(operation.duration)
        if duration is None:
            raise ValueError("Pulse wait duration must be statically known")
        resource = self._select_frame(operation.frame)
        self.tracker.wait(
            self._schedule_duration(duration),
            self._continuous_signal(resource, duration),
        )
        self._frames[operation.result] = resource

    @visit.register
    def _(self, operation: SynchronizeOp) -> None:
        resources = [self._resource_for(frame) for frame in operation.frames]
        self._frames.update(zip(operation.results, resources, strict=True))

    @visit.register
    def _(self, operation: PulseOp) -> None:
        resource = self._select_frame(operation.frame)
        try:
            duration, signal = self._waveforms[operation.waveform]
        except KeyError as error:
            raise ValueError(
                "Pulse waveform must be visited before pulse operation"
            ) from error
        self.tracker.pulse(self._schedule_duration(duration), signal)
        self._frames[operation.result] = resource

    @visit.register
    def _(self, operation: StartContinuousWaveformOp) -> None:
        amplitude = self._scalar(operation.amplitude)
        if amplitude is None:
            raise ValueError("Pulse continuous waveform amplitude must be statically known")
        resource = self._select_frame(operation.frame)
        self._continuous_amplitudes[resource] = complex(amplitude)
        self.tracker.mark("start continuous waveform")
        self._frames[operation.result] = resource

    @visit.register
    def _(self, operation: StopContinuousWaveformOp) -> None:
        resource = self._select_frame(operation.frame)
        self._continuous_amplitudes[resource] = None
        self.tracker.mark("stop continuous waveform")
        self._frames[operation.result] = resource

    @visit.register
    def _(self, operation: AcquireOp) -> None:
        duration = self._scalar(operation.duration)
        if duration is None:
            raise ValueError("Pulse acquisition duration must be statically known")
        resource = self._select_frame(operation.frame)
        self.tracker.acquire(
            self._schedule_duration(duration),
            self._continuous_signal(resource, duration),
            operation.label.data if operation.label is not None else "acquire",
        )
        self._frames[operation.frame_result] = resource

    @visit.register
    def _(self, operation: ParallelOp) -> None:
        """Place each lane's events from the region's start, on the parent frame's row.

        Lanes overlap in time. Before each operation, the frame's time moves to where that
        operation's lane has reached, so lanes may interleave in block order. The frame
        resumes at the end of the longest lane.
        """
        resource = self._select_frame(operation.frame)
        start = self.tracker.time
        lane_times: dict[SSAValue, float] = {}
        for lane in operation.lanes:
            self._frames[lane] = resource
            lane_times[lane] = start

        for inner in operation.body.block.ops:
            if isinstance(inner, YieldOp):
                continue
            # The verifier only allows pulses, acquisitions and waits here, so each one
            # takes a lane as its frame and returns the lane's next frame first.
            self.tracker.move_to(lane_times.pop(inner.frame))
            inner.accept(self)
            lane_times[inner.results[0]] = self.tracker.time

        self.tracker.select(resource)
        self.tracker.move_to(max(lane_times.values()))
        self._frames[operation.frame_result] = resource

    def _resource_for(self, frame: SSAValue) -> str:
        try:
            return self._frames[frame]
        except KeyError as error:
            raise ValueError("Pulse frame must be visited before it is used") from error

    def _select_frame(self, frame: SSAValue) -> str:
        resource = self._resource_for(frame)
        self.tracker.select(resource)
        return resource

    def _schedule_duration(self, duration_ps: int) -> float:
        """Convert a Pulse IR duration to the configured schedule unit."""
        return duration_ps / self._picoseconds_per_schedule_unit

    def _continuous_signal(self, resource: str, duration_ps: int) -> np.ndarray | None:
        amplitude = self._continuous_amplitudes[resource]
        if duration_ps == 0:
            return None
        if amplitude is None:
            return np.zeros(2, dtype=complex)
        sample_count = min(
            max(round(duration_ps / self.sample_time_ps), 2),
            10_000,
        )
        return np.full(sample_count, amplitude, dtype=complex)

    @staticmethod
    def _scalar(value: SSAValue) -> float | complex | None:
        constant = ConstantLike.get_constant_value(value)
        literal = getattr(constant, "literal_value", None)
        if literal is None:
            return None
        return literal


def build_pulse_schedule(
    module: ModuleOp,
    *,
    sample_time_ps: int = 1_000,
    time_unit: str = "s",
) -> ScheduleTracker:
    """Walk a Pulse module and record one execution of its entry-block schedule.

    A canonical top-level static ``scf.for`` shot loop is visualised once without
    modifying the input IR. ``pulse.parallel`` regions are allowed, at the top level and in
    the shot loop; other region-bearing operations and nested control flow are rejected.

    :param module: Pulse module containing the executable entry block.
    :param sample_time_ps: Sample period for analytical and continuous waveforms in
        picoseconds.
    :param time_unit: Unit used for schedule tracker durations.
    :returns: The populated schedule tracker.
    """
    from qat.experimental.dialect.pulse.ir.interfaces import PulseOperationInterface
    from qat.experimental.dialect.pulse.utils import pulse_entry_block

    tracker = ScheduleTracker()
    visitor = PulseScheduleVisitor(
        tracker,
        sample_time_ps=sample_time_ps,
        time_unit=time_unit,
    )
    for operation in _one_shot_operations(pulse_entry_block(module)):
        if isinstance(operation, PulseOperationInterface):
            operation.accept(visitor)
        elif isinstance(operation, AddOp | SubOp | MixOp) and isinstance(
            operation.result.type, WaveformType
        ):
            visitor.visit(operation)
    return tracker


def _one_shot_operations(block: Block) -> tuple[Operation, ...]:
    """Return a read-only, one-iteration view of a canonical Pulse shot loop."""

    operations = tuple(block.ops)
    region_operations = tuple(
        operation for operation in operations if _is_control_flow(operation)
    )
    if not region_operations:
        return operations
    if len(region_operations) != 1 or not isinstance(region_operations[0], scf.ForOp):
        found = region_operations[0]
        raise ValueError(
            f"Pulse schedule plotting supports only one top-level static scf.for shot "
            f"loop, found {found.name}"
        )

    loop = region_operations[0]
    bounds: list[int] = []
    for bound in (loop.lb, loop.ub, loop.step):
        owner = bound.owner
        if not isinstance(owner, arith.ConstantOp):
            raise ValueError("Pulse schedule shot loop requires static bounds")
        bounds.append(owner.value.value.data)
    lower, upper, step = bounds
    if step == 0 or len(range(lower, upper, step)) < 1:
        raise ValueError("Pulse schedule shot loop must execute at least once")

    body_operations = tuple(loop.body.block.ops)
    nested = next(
        (operation for operation in body_operations if _is_control_flow(operation)), None
    )
    if nested is not None:
        raise ValueError(
            f"Pulse schedule plotting does not support nested control flow, found "
            f"{nested.name}"
        )

    flattened: list[Operation] = []
    for operation in operations:
        if operation is loop:
            flattened.extend(body_operations)
        else:
            flattened.append(operation)
    return tuple(flattened)


def _is_control_flow(operation: Operation) -> bool:
    """Whether an operation is control flow: it has regions and is not a pulse operation.

    A ``pulse.parallel`` read-out region is a pulse operation, so it is not control flow.
    """
    return bool(operation.regions) and not isinstance(operation, PulseOperationInterface)
