# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Builders shared by the pulse dialect tests."""

from xdsl.dialects.builtin import ModuleOp, StringAttr
from xdsl.dialects.func import ReturnOp
from xdsl.ir import Operation, SSAValue

from qat.experimental.dialect.pulse.ir import (
    AcquireOp,
    AmplitudeAttr,
    ConstantOp,
    CreateFrameOp,
    FrequencyAttr,
    IntegrateOp,
    ParallelOp,
    PulseOp,
    SquareWaveformOp,
    TimeAttr,
    WaitOp,
    YieldOp,
)

from tests.unit.utils.ir import build_module_from_ops


def build_readout_region(
    frame: SSAValue,
    waveform: SSAValue,
    delay: SSAValue,
    duration: SSAValue,
    yield_acquisition: bool = True,
) -> ParallelOp:
    """Builds a read-out region: a pulse on one lane, and a wait then an acquisition on the
    other.

    :param frame: The frame the region runs on.
    :param waveform: The waveform played on the first lane.
    :param delay: The wait before the acquisition on the second lane.
    :param duration: The duration of the acquisition.
    :param yield_acquisition: Whether the region yields the acquisition.
    :returns: The region, with its body built and ended by a yield.
    """
    parallel = ParallelOp(frame, 2, acquisitions=1 if yield_acquisition else 0)
    lane_0, lane_1 = parallel.lanes
    pulse = PulseOp(lane_0, waveform)
    wait = WaitOp(lane_1, delay)
    acquire = AcquireOp(wait.result, duration)
    yielded = [acquire.acquisition_result] if yield_acquisition else []
    parallel.body.block.add_ops([pulse, wait, acquire, YieldOp(*yielded)])
    return parallel


def build_wait_region(
    frame: SSAValue, num_lanes: int, waits: list[tuple[int, int]]
) -> tuple[list[Operation], ParallelOp]:
    """Builds a region whose lanes only wait, so each lane's length is easy to work out.

    :param frame: The frame the region runs on.
    :param num_lanes: The number of lanes.
    :param waits: ``(lane, duration)`` pairs, one per wait, in block order. Durations are
        in picoseconds. Lanes with no wait are left empty.
    :returns: The duration constants, which go before the region, then the region.
    """
    durations = [ConstantOp(TimeAttr(duration)) for _, duration in waits]
    parallel = ParallelOp(frame, num_lanes)
    lane_frames = list(parallel.lanes)
    for (lane, _), duration in zip(waits, durations, strict=True):
        wait = WaitOp(lane_frames[lane], duration.result)
        parallel.body.block.add_op(wait)
        lane_frames[lane] = wait.result
    parallel.body.block.add_op(YieldOp())
    return [*durations, parallel], parallel


def build_readout_program(
    port: str = "q0_measure",
    pulse_width: int = 1_600_000,
    delay: int = 240_000,
    acquire_duration: int = 1_360_000,
) -> tuple[ModuleOp, ParallelOp]:
    """Builds a module whose main function plays a read-out region on one frame and
    integrates the acquisition. The pulse plays a square waveform.

    :param port: The port of the frame.
    :param pulse_width: The width of the square waveform, in picoseconds.
    :param delay: The wait before the acquisition, in picoseconds.
    :param acquire_duration: The duration of the acquisition, in picoseconds.
    :returns: The module and its read-out region.
    """
    frequency = ConstantOp(FrequencyAttr(6.8e9))
    frame = CreateFrameOp(frequency, StringAttr(port))
    width = ConstantOp(TimeAttr(pulse_width))
    amplitude = ConstantOp(AmplitudeAttr(0.5))
    waveform = SquareWaveformOp(width, amplitude)
    delay_op = ConstantOp(TimeAttr(delay))
    duration_op = ConstantOp(TimeAttr(acquire_duration))
    parallel = build_readout_region(
        frame.result, waveform.result, delay_op.result, duration_op.result
    )
    integrate = IntegrateOp(parallel.acquisitions[0])
    module = build_module_from_ops(
        [frequency, frame, width, amplitude, waveform, delay_op, duration_op]
        + [parallel, integrate, ReturnOp()]
    )
    return module, parallel
