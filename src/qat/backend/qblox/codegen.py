# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Oxford Quantum Circuits Ltd

from collections import defaultdict
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from numbers import Number

import numpy as np
from compiler_config.config import CompilerConfig
from more_itertools import partition

from qat.backend.base import AllocatingBackend
from qat.backend.codegen_base import DfsTraversal
from qat.backend.passes.purr.analysis import (
    BindingPass,
    CFGResult,
    ReadWriteResult,
    ScopingResult,
    TILegalisationPass,
    TriagePass,
)
from qat.backend.passes.purr.transform import ScopePeeling
from qat.backend.qblox.config.specification import LoConfig, ModuleConfig, SequencerConfig
from qat.backend.qblox.execution import DEFAULT_TIMEOUT_SECONDS, QbloxPackage, QbloxProgram
from qat.backend.qblox.ir import Opcode, SequenceBuilder
from qat.backend.qblox.passes.analysis import (
    AllocationManager,
    BindingResult,
    IterBound,
    PreCodegenResult,
    QbloxLegalisationPass,
    TriageResult,
)
from qat.backend.qblox.target_data import (
    CONTROL_SEQUENCER_DATA,
    TARGET_DATA,
    QbloxTargetData,
)
from qat.core.metrics_base import MetricsManager
from qat.core.pass_base import PassManager
from qat.core.result_base import ResultManager
from qat.executables import Executable
from qat.ir.instructions import Assign
from qat.purr.backends.utilities import evaluate_shape
from qat.purr.compiler.builders import InstructionBuilder
from qat.purr.compiler.devices import PulseChannel, PulseShapeType
from qat.purr.compiler.execution import DeviceInjectors, SweepIterator
from qat.purr.compiler.hardware_models import QuantumHardwareModel
from qat.purr.compiler.instructions import (
    Acquire,
    CustomPulse,
    Delay,
    DeviceUpdate,
    FrequencyShift,
    Id,
    Instruction,
    MeasurePulse,
    PhaseReset,
    PhaseShift,
    PostProcessing,
    Pulse,
    QuantumInstruction,
    Repeat,
    Sweep,
    Synchronize,
    Variable,
    Waveform,
    calculate_duration,
)
from qat.purr.utils.logger import get_default_logger

log = get_default_logger()


def _get_lo_lanes(lo: LoConfig, connections: set[str]) -> set[str]:
    """Return the LO lanes used by a sequencer with these connections.

    Lane ``x`` is set via ``lo.x_freq``.

    - QCM-RF (``out0_en``/``out1_en`` set): one LO per output, ``out0`` and ``out1``.
    - QRM-RF/QRC: ``out0``/``in0`` share ``out0_in0`` (if ``out0_in0_en``), ``out1``/``in1``
      share ``out1_in1``.
    - ``out2``-``out5``: one LO per output.
    """
    per_output = bool(lo.out0_en or lo.out1_en)
    lanes = set()
    if lo.out0_en and "out0" in connections:
        lanes.add("out0")
    if lo.out1_en and "out1" in connections:
        lanes.add("out1")
    if not per_output and lo.out0_in0_en and connections & {"out0", "in0"}:
        lanes.add("out0_in0")
    if not per_output and connections & {"out1", "in1"}:
        lanes.add("out1_in1")
    lanes.update(f"out{n}" for n in range(2, 6) if f"out{n}" in connections)
    return lanes


def _get_package_lo(
    target: PulseChannel, connections: set[str], lo_freq: float
) -> LoConfig:
    """Return the LO config for the package of a sequencer on ``target``.

    A new config is built, so per-package values don't leak into the model or other
    packages. Only this sequencer's lanes get ``lo_freq``, so stale model frequencies aren't
    re-applied. ``out0_in0_en`` is dropped on QRC, which has no LO enables. The lanes are
    found from the model's LO first, so a QRC readout still gets a frequency.

    The config doesn't carry the module type, so QRC channels are recognised by their ID,
    e.g. ``"CLUSTER_QRC-Slot1-CH0"``.
    """
    is_qrc = "QRC" in target.physical_channel.id
    model_lo = target.physical_channel.config.module.lo
    lanes = _get_lo_lanes(model_lo, connections)
    lo = LoConfig(
        **model_lo.model_dump(exclude={f for f in LoConfig.model_fields if "_freq" in f}),
        **{f"{lane}_freq": lo_freq for lane in lanes},
    )
    if is_qrc:
        lo.out0_in0_en = None
    return lo


def _check_shared_lo_conflicts(
    packages: Iterable[QbloxPackage],
) -> None:
    """Raise if packages on one module need different frequencies from one LO lane.

    A package's lanes are the LO frequencies it sets, which ``create_package`` limits to
    the lanes its sequencer uses. The LO enables aren't used, as they are dropped from QRC
    packages.
    """
    requests: dict[tuple[str | None, int, str], dict[str, float]] = defaultdict(dict)
    for package in packages:
        for field, freq in package.mod_config.lo.model_dump(exclude_none=True).items():
            if field.endswith("_freq"):
                key = (package.instrument_id, package.slot_idx, field.removesuffix("_freq"))
                requests[key][package.pulse_channel_id] = freq

    for (instrument_id, slot_idx, lane), by_channel in requests.items():
        if len(set(by_channel.values())) > 1:
            details = ", ".join(f"{ch} at {freq} Hz" for ch, freq in by_channel.items())
            raise ValueError(
                f"LO lane {lane} on the module in slot {slot_idx} of instrument "
                f"{instrument_id} can only have one frequency, but these pulse channels "
                f"need different ones: {details}."
            )


def _debug_info_enabled(compiler_config: CompilerConfig | None) -> bool:
    """Whether ``compiler_config`` asks for debug info to be recorded.

    Reads the flag with ``getattr`` so that no compiler config, or a release of
    ``compiler-config`` that predates ``enable_debug_info``, leaves debug info disabled.
    """
    return bool(getattr(compiler_config, "enable_debug_info", False))


class QbloxContext:
    def __init__(
        self,
        rw_result: ReadWriteResult,
        iter_bounds: dict[str, IterBound],
        alloc_mgr: AllocationManager = None,
        target_data: QbloxTargetData = None,
        enable_timeline_debug_info: bool = False,
    ):
        self.inits: dict[str, list[Instruction]] = rw_result.inits
        self.reads: dict[str, list[Instruction]] = rw_result.reads
        self.writes: dict[str, list[Instruction]] = rw_result.writes
        self.iter_bounds = iter_bounds
        self.alloc_mgr = alloc_mgr or AllocationManager()
        self.target_data = target_data or TARGET_DATA

        self.sequence_builder = SequenceBuilder()
        self.sequencer_config = SequencerConfig()

        self._num_hw_avg = 1  # Technically disabled
        self._wf_memory: int = (
            self.target_data.CONTROL_SEQUENCER_DATA.max_sample_size_waveforms
        )
        self._wf_index: int = 0
        self._acq_index: int = 0
        self._wgt_index: int = 0

        self._accumulated_duration: float | None = 0
        self._frequency: float = 0.0  # Tracks frequency shifts on the target
        self._accumulated_phase: float | None = 0.0
        # True while a `set_ph_delta` or `reset_ph` waits for the next `play`, `upd_param`
        # or acquire to apply it.
        self._phase_pending: bool = False
        # How many sweep bodies are being emitted. Inside one, phase updates are applied
        # straight away, as before (see `shift_phase`).
        self._sweep_depth: int = 0
        self._timeline: list[np.ndarray] | None = [] if enable_timeline_debug_info else None

    def __enter__(self):
        """Serves as the prologue."""

        self.clear()

        self.sequence_builder.set_mrk(3)
        self.sequence_builder.set_latch_en(1, 4)
        self.sequence_builder.upd_param(self.target_data.CONTROL_SEQUENCER_DATA.grid_time)

        for name, register in self.alloc_mgr.registers.items():
            self.sequence_builder.move(
                0,
                register,
                f"Precautionary initialisation for variable {name}",
            )

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Serves as the epilogue."""

        self.sequence_builder.stop()

    @property
    def has_static_duration(self) -> bool:
        return self._accumulated_duration is not None

    @property
    def duration(self):
        if self._accumulated_duration is not None:
            return self._accumulated_duration

        raise ValueError("Cannot determine duration statically in dynamic settings")

    @property
    def phase(self):
        if self._accumulated_phase is not None:
            return self._accumulated_phase

        raise ValueError("Cannot determine phase statically in dynamic settings")

    def create_package(
        self, target: PulseChannel, seq_idx: int, slot_idx: int
    ) -> QbloxPackage:
        lo_freq, nco_freq = TILegalisationPass.decompose_freq(target.frequency, target)

        qblox_config = target.physical_channel.config
        seq_config: SequencerConfig = qblox_config.sequencers[seq_idx].model_copy(deep=True)
        connections = set(seq_config.connection.bulk_value)
        lo = _get_package_lo(target, connections, lo_freq)
        mod_config: ModuleConfig = qblox_config.module.model_copy(
            update={"lo": lo}, deep=True
        )

        # Customise Module config
        if {"in0"} <= connections:
            mod_config.scope_acq.sequencer_select = seq_idx
            mod_config.scope_acq.trigger_mode_path0 = "sequencer"
            mod_config.scope_acq.trigger_mode_path1 = "sequencer"
            mod_config.scope_acq.avg_mode_en_path0 = True
            mod_config.scope_acq.avg_mode_en_path1 = True

        if {"in1"} <= connections:
            mod_config.scope_acq.sequencer_select = seq_idx
            mod_config.scope_acq.trigger_mode_path2 = "sequencer"
            mod_config.scope_acq.trigger_mode_path3 = "sequencer"
            mod_config.scope_acq.avg_mode_en_path2 = True
            mod_config.scope_acq.avg_mode_en_path3 = True

        # Customise Sequencer config
        # The NCO has a 0.25 Hz resolution, so round to the nearest step.
        steps_per_hz = CONTROL_SEQUENCER_DATA.nco_freq_steps_per_hz
        seq_config.nco.freq = round(nco_freq * steps_per_hz) / steps_per_hz
        seq_config.nco.prop_delay_comp_en = True
        # QRC sequencers have no modulation or demodulation enables.
        if "QRC" in target.physical_channel.id:
            seq_config.awg.mod_en = None
            seq_config.demod_en_acq = None
        seq_config.square_weight_acq.integration_length = (
            self.sequencer_config.square_weight_acq.integration_length
        )
        seq_config.thresholded_acq.rotation = self.sequencer_config.thresholded_acq.rotation
        seq_config.thresholded_acq.threshold = (
            self.sequencer_config.thresholded_acq.threshold
        )

        timeline = None
        if self._timeline is not None:
            timeline = (
                np.concatenate(self._timeline)
                if self._timeline
                else np.empty(0, dtype=complex)
            )

        return QbloxPackage(
            pulse_channel_id=target.full_id(),
            physical_channel_id=target.physical_channel_id,
            seq_idx=seq_idx,
            seq_config=seq_config,
            slot_idx=slot_idx,
            instrument_id=target.physical_channel.baseband.instrument_id,
            mod_config=mod_config,
            sequence=self.sequence_builder.build(),
            timeline=timeline,
        )

    def is_empty(self):
        """Masks away yet-to-be-supported second-state, cancellation, and cross cancellation
        targets This is temporary and criteria will change with more features coming in."""
        return not (
            self.sequence_builder.waveforms
            or self.sequence_builder.acquisitions
            or [
                inst
                for inst in self.sequence_builder.q1asm_instructions
                if inst.opcode
                in [
                    Opcode.PLAY,
                    Opcode.SET_AWG_OFFSET,
                    Opcode.SET_AWG_GAIN,
                    Opcode.ACQUIRE,
                    Opcode.ACQUIRE_TTL,
                    Opcode.ACQUIRE_WEIGHED,
                ]
            ]
        )

    def clear(self):
        self.sequence_builder.waveforms.clear()
        self.sequence_builder.acquisitions.clear()
        self.sequence_builder.weights.clear()
        self.sequence_builder.q1asm_instructions.clear()

    def wait_imm(self, duration: int):
        """Waits for `duration` nanoseconds expressed as an immediate.

        `duration` must be positive
        """

        if duration <= 0:
            log.debug(f"Expected positive duration, but got {duration}")
            return

        quotient = duration // self.target_data.Q1ASM_DATA.max_wait_time
        remainder = duration % self.target_data.Q1ASM_DATA.max_wait_time

        # A zero remainder needs no final `wait`, so only a nonzero one below the grid time
        # is rounded up. Rounding zero up would make an exact multiple of the maximum wait
        # 4 ns too long.
        if 0 < remainder < self.target_data.CONTROL_SEQUENCER_DATA.grid_time:
            log.debug(
                f"Rounding up {remainder} ns to "
                f"{self.target_data.CONTROL_SEQUENCER_DATA.grid_time} ns"
            )
            remainder = self.target_data.CONTROL_SEQUENCER_DATA.grid_time
            duration = quotient * self.target_data.Q1ASM_DATA.max_wait_time + remainder

        if quotient >= self.target_data.Q1ASM_DATA.loop_unroll_threshold:
            with self._loop("wait_label", quotient):
                self.sequence_builder.wait(self.target_data.Q1ASM_DATA.max_wait_time)
        elif quotient >= 1:
            for _ in range(quotient):
                self.sequence_builder.wait(self.target_data.Q1ASM_DATA.max_wait_time)

        if remainder:
            self.sequence_builder.wait(remainder)

    def wait_reg(self, duration: str):
        """A mere `wait RX` in general has undefined runtime behaviour.

        This is a useful helper to dynamically wait for a `duration` nanoseconds expressed
        as a register. `iter_reg` is a short-lived register only used as an interator.
        Customer is responsible for (de)allocation.
        """

        batch_enter = self.alloc_mgr.label_gen("batch_enter")
        batch_exit = self.alloc_mgr.label_gen("batch_exit")
        remainder = self.alloc_mgr.label_gen("remainder")
        round_up = self.alloc_mgr.label_gen("round_up")

        with self.alloc_mgr.reg_borrow("tmp") as iter_reg:
            if duration != iter_reg:
                self.sequence_builder.move(
                    duration,
                    iter_reg,
                    f"Avoids cluttering {duration} as it's likely used as an accumulator",
                )
                self.sequence_builder.nop()

            self.sequence_builder.jlt(
                iter_reg, self.target_data.CONTROL_SEQUENCER_DATA.grid_time, round_up
            )
            self.sequence_builder.jlt(
                iter_reg, self.target_data.Q1ASM_DATA.max_wait_time, remainder
            )
            self.sequence_builder.label(batch_enter)
            self.sequence_builder.wait(self.target_data.Q1ASM_DATA.max_wait_time)
            self.sequence_builder.sub(
                iter_reg, self.target_data.Q1ASM_DATA.max_wait_time, iter_reg
            )
            self.sequence_builder.nop()
            self.sequence_builder.jge(
                iter_reg, self.target_data.Q1ASM_DATA.max_wait_time, batch_enter
            )
            self.sequence_builder.jge(
                iter_reg, self.target_data.CONTROL_SEQUENCER_DATA.grid_time, remainder
            )
            self.sequence_builder.label(round_up)
            self.sequence_builder.jlt(iter_reg, 1, batch_exit)
            self.sequence_builder.move(
                self.target_data.CONTROL_SEQUENCER_DATA.grid_time, iter_reg, "Rounding up"
            )
            self.sequence_builder.nop()
            self.sequence_builder.label(remainder)
            self.sequence_builder.wait(iter_reg)
            self.sequence_builder.label(batch_exit)

    def ledger(self, duration: int | str, pulse: np.ndarray = None):
        """A helper method to keep track of the durations and phase as the codegen runs.

        Every little bit of time is accounted for. When timeline recording is enabled, a
        timeline object (in static cases) is also kept up-to-date for debugging and
        visualisation purposes.
        """

        if isinstance(duration, int):
            assert pulse is None or pulse.size == duration
            if self._accumulated_duration is not None:
                self._accumulated_duration += duration
            if self._timeline is not None:
                if pulse is None:
                    pulse = np.zeros(duration, dtype=complex)
                else:
                    # Copy so the timeline never aliases the caller's array, and so it
                    # is always complex.
                    pulse = np.array(pulse, dtype=complex)
                    if self._accumulated_phase:
                        pulse *= np.exp(1.0j * self._accumulated_phase)
                self._timeline.append(pulse)
        elif isinstance(duration, str):
            self._accumulated_duration = None
            self._timeline = None  # Destroy the timeline as we are in dynamic setting
        else:
            raise ValueError(f"Expected legal immediate or register, but got {duration}")

    def _phase_applied(self):
        """Records that a `play`, `upd_param` or acquire was just emitted, which applies any
        pending phase update."""

        self._phase_pending = False

    def _apply_pending_phase(self):
        """Applies a pending phase update with `upd_param`, booking its time.

        Called before another phase update. Two updates pending at once can overwrite rather
        than add on Qblox (COMPILER-1810), so the first must be applied before the second.
        This only adds time when two phase updates come back to back with no `play` between
        them, which in practice means a register (swept) shift next to a fixed one.
        """

        if self._phase_pending:
            grid_time = self.target_data.CONTROL_SEQUENCER_DATA.grid_time
            self.sequence_builder.upd_param(grid_time)
            self.ledger(grid_time)
            self._phase_applied()

    @contextmanager
    def _loop(self, label: str, count: int = 1):
        """This context can be used to avoid unrolling loops but needs manual addition of
        the 0 iteration either immediately after the yield or immediately after the context
        has exited."""

        label = self.alloc_mgr.label_gen(label)
        register = self.alloc_mgr.reg_alloc(label)
        self.sequence_builder.move(count, register)
        self.sequence_builder.nop()
        self.sequence_builder.label(label)
        yield register
        self.sequence_builder.loop(register, label)
        self.alloc_mgr.reg_free(register)

    @contextmanager
    def _modulo_reg(self, a: str, n: int):
        """Helpful context that prepares a temporary register b such that a ≅ b [n] where n
        is some immediate constant batch size."""

        if not isinstance(n, int) or n < 2:
            raise ValueError(
                f"Invalid batch size. Expected an integer >= 2, but got {n} instead"
            )

        batch_enter = self.alloc_mgr.label_gen("batch_enter")
        batch_exit = self.alloc_mgr.label_gen("batch_exit")

        iter_reg = self.alloc_mgr.reg_alloc("tmp")
        if a != iter_reg:
            self.sequence_builder.move(
                a,
                iter_reg,
                f"Avoids cluttering {a} as it's likely used as an accumulator",
            )
            self.sequence_builder.nop()

        self.sequence_builder.jlt(iter_reg, n, batch_exit)
        self.sequence_builder.label(batch_enter)
        self.sequence_builder.sub(iter_reg, n, iter_reg)
        self.sequence_builder.nop()
        self.sequence_builder.jge(iter_reg, n, batch_enter)
        self.sequence_builder.label(batch_exit)
        yield iter_reg
        self.alloc_mgr.reg_free(iter_reg)

    def _upd_param_imm(self, duration: int):
        self.sequence_builder.upd_param(self.target_data.CONTROL_SEQUENCER_DATA.grid_time)
        self.wait_imm(duration - self.target_data.CONTROL_SEQUENCER_DATA.grid_time)

    def _upd_param_reg(self, duration: str):
        """Update latched parameters and wait for `duration` nanoseconds expressed as a
        register.

        If `duration` is less than the threshold
        self.target_data.CONTROL_SEQUENCER_DATA.grid_time, the generates assembly rounds up
        and waits for self.target_data.CONTROL_SEQUENCER_DATA.grid_time.

        Note that the `up_param` instruction is defined only for an immediate operand which
        must be at least self.target_data.CONTROL_SEQUENCER_DATA.grid_time. Therefore,
        technically we're already forced to round up.
        """

        batch_enter = self.alloc_mgr.label_gen("batch_enter")
        batch_exit = self.alloc_mgr.label_gen("batch_exit")
        remainder = self.alloc_mgr.label_gen("remainder")

        self.sequence_builder.upd_param(self.target_data.CONTROL_SEQUENCER_DATA.grid_time)
        with self.alloc_mgr.reg_borrow("tmp") as iter_reg:
            self.sequence_builder.jlt(
                duration,
                self.target_data.CONTROL_SEQUENCER_DATA.grid_time,
                batch_exit,
                "Guards against risky underflow",
            )
            self.sequence_builder.sub(
                duration, self.target_data.CONTROL_SEQUENCER_DATA.grid_time, iter_reg
            )
            self.sequence_builder.nop()

            self.sequence_builder.jlt(
                iter_reg, self.target_data.CONTROL_SEQUENCER_DATA.grid_time, batch_exit
            )
            self.sequence_builder.jlt(
                iter_reg, self.target_data.Q1ASM_DATA.max_wait_time, remainder
            )
            self.sequence_builder.label(batch_enter)
            self.sequence_builder.wait(self.target_data.Q1ASM_DATA.max_wait_time)
            self.sequence_builder.sub(
                iter_reg, self.target_data.Q1ASM_DATA.max_wait_time, iter_reg
            )
            self.sequence_builder.nop()
            self.sequence_builder.jge(
                iter_reg, self.target_data.Q1ASM_DATA.max_wait_time, batch_enter
            )
            self.sequence_builder.jlt(
                iter_reg, self.target_data.CONTROL_SEQUENCER_DATA.grid_time, batch_exit
            )
            self.sequence_builder.label(remainder)
            self.sequence_builder.wait(iter_reg)
            self.sequence_builder.label(batch_exit)

    def _evaluate_waveform(
        self, waveform: Waveform, target: PulseChannel, num_samples: int | None = None
    ):
        """The waveform is evaluated as a 1d complex array.

        In QBlox, the Real and Imag parts of the pulse represent the digital offset on the
        AWG. They both must be within range [-1, 1].
        """

        if num_samples is None:
            num_samples = int(calculate_duration(waveform))
        dt = target.sample_time
        length = num_samples * dt
        centre = length / 2.0
        t = np.linspace(
            start=-centre + 0.5 * dt, stop=length - centre - 0.5 * dt, num=num_samples
        )
        pulse = evaluate_shape(waveform, t)
        scale = target.scale
        if isinstance(waveform, Pulse | CustomPulse) and waveform.ignore_channel_scale:
            scale = 1

        pulse *= scale
        pulse += target.bias

        if ((pulse.real < -1) | (pulse.real > 1)).any():
            raise ValueError(
                "Voltage range for I exceeded. Make sure all I values are within the range "
                "[-1, 1]"
            )
        if ((pulse.imag < -1) | (pulse.imag > 1)).any():
            raise ValueError(
                "Voltage range for Q exceeded. Make sure all I values are within the range "
                "[-1, 1]"
            )

        return pulse

    def _evaluate_square_pulse(self, pulse: Pulse, target: PulseChannel):
        bias = target.bias
        scale = 1.0 + 0.0j if pulse.ignore_channel_scale else target.scale

        pulse_amp = pulse.scale_factor * pulse.amp
        pulse_amp = scale * pulse_amp + bias

        if np.abs(pulse_amp.real) > 1 or np.abs(pulse_amp.imag) > 1:
            raise ValueError(
                f"""
                Voltage range for I or Q exceeded. Current values:
                waveform.scale_factor: {pulse.scale_factor}
                waveform.amp: {pulse.amp}
                (Channel) scale: {scale}
                (Channel) bias: {bias}
                """
            )

        return pulse_amp

    def _register_signal(self, waveform, target, data, name):
        index = self.sequence_builder.lookup_waveform_by_data(data)
        if index is not None:
            log.debug(
                f"Reusing signal {name} at index {index} for pulse {waveform} on channel "
                f"{target}"
            )
        elif data.size > self._wf_memory:
            raise ValueError(
                f"No more waveform memory left for signal {name} of pulse {waveform} on "
                f"channel {target}"
            )
        else:
            wf_hash = hash(waveform)
            wf_name = type(waveform).__name__
            if isinstance(waveform, Pulse):
                wf_name = waveform.shape.name

            index = self._wf_index
            self.sequence_builder.add_waveform(
                f"{wf_name}_{wf_hash}_{name}", index, data.tolist()
            )
            self._wf_memory = self._wf_memory - data.size
            self._wf_index = self._wf_index + 1

        return index

    def _register_waveform(self, waveform, target, data):
        i_index = self._register_signal(waveform, target, data.real, "I")
        q_index = self._register_signal(waveform, target, data.imag, "Q")
        return i_index, q_index

    def _register_acquisition(self, acq_name: str, num_bins: int | str):
        acq_index = self._acq_index
        self.sequence_builder.add_acquisition(acq_name, acq_index, num_bins)
        self._acq_index = acq_index + 1
        return acq_index

    def _register_weight(self, name: str, weight: np.ndarray):
        wgt_index = self._wgt_index
        self.sequence_builder.add_weight(name, wgt_index, weight.tolist())
        self._wgt_index = wgt_index + 1
        return wgt_index

    def _do_acquire(self, wgt_name, acq_filter, acq_index, acq_bin, acq_width):
        legal_acq_width = min(acq_width, self.target_data.Q1ASM_DATA.max_wait_time)
        if acq_filter:
            weight = acq_filter.samples
            wgt_i_index = self._register_weight(f"{wgt_name}_weight_I", weight.real)
            wgt_q_index = self._register_weight(f"{wgt_name}_weight_Q", weight.imag)

            # TODO - silly convoluted way of using the `acquire_weighed` instruction
            # TODO - simplify when Qblox supports more freedom of memory addressing
            with (
                self.alloc_mgr.reg_borrow("wgt_i") as wgt_i_reg,
                self.alloc_mgr.reg_borrow("wgt_q") as wgt_q_reg,
            ):
                self.sequence_builder.move(wgt_i_index, wgt_i_reg)
                self.sequence_builder.move(wgt_q_index, wgt_q_reg)
                self.sequence_builder.nop()

                self.sequence_builder.acquire_weighed(
                    acq_index, acq_bin, wgt_i_reg, wgt_q_reg, legal_acq_width
                )
        else:
            self.sequence_builder.acquire(acq_index, acq_bin, legal_acq_width)

        self.wait_imm(acq_width - legal_acq_width)

    @contextmanager
    def _wrapper_pulse(
        self,
        delay_width,
        pulse_width,
        pulse_shape,
        i_steps,
        q_steps,
        i_index,
        q_index,
    ):
        effective_width = max(
            min(pulse_width, delay_width), self.target_data.CONTROL_SEQUENCER_DATA.grid_time
        )
        if pulse_shape == PulseShapeType.SQUARE:
            self.sequence_builder.set_awg_offs(i_steps, q_steps)
            self.sequence_builder.upd_param(effective_width)
        else:
            self.sequence_builder.play(i_index, q_index, effective_width)
        remaining_width = pulse_width - effective_width
        if remaining_width < self.target_data.CONTROL_SEQUENCER_DATA.grid_time:
            raise ValueError(
                "Remaining width after delay must be at least "
                f"{self.target_data.CONTROL_SEQUENCER_DATA.grid_time} ns. Got pulse width "
                f"= {pulse_width} ns, delay width = {delay_width} ns. This leaves "
                f"{remaining_width} ns, which isn't enough to trigger acquisition "
                "afterwards. Adjust the pulse width or delay width values so that the "
                "following holds: pulse_width - max(min(pulse_width, delay_width), "
                "self.target_data.CONTROL_SEQUENCER_DATA.grid_time) >= "
                "self.target_data.CONTROL_SEQUENCER_DATA.grid_time"
            )
        yield remaining_width
        if pulse_shape == PulseShapeType.SQUARE:
            self.sequence_builder.set_awg_offs(0, 0)
            self.sequence_builder.upd_param(
                self.target_data.CONTROL_SEQUENCER_DATA.grid_time
            )

            self.ledger(self.target_data.CONTROL_SEQUENCER_DATA.grid_time)

    @contextmanager
    def _wrapper_cond(self, mask, operator, duration):
        """A wrapper for conditional regions."""

        self.sequence_builder.set_cond(
            1, mask, operator, duration, "Start of conditional region"
        )
        yield
        self.sequence_builder.set_cond(
            0, mask, operator, duration, "End of conditional region"
        )

    def id(self):
        self.sequence_builder.nop()

    def delay(self, inst: Delay):
        if isinstance(inst.duration, Variable):
            duration = self.alloc_mgr.registers[inst.duration.name]
            self.wait_reg(duration)
        elif isinstance(inst.duration, Number):
            duration = int(calculate_duration(inst))
            self.wait_imm(duration)
        else:
            raise ValueError(f"Expected a Variable or a Number but got {inst.duration}")

        self.ledger(duration)

    def shift_frequency(self, inst, target):
        # TODO - discuss w/t quantum_target.fixed_if is True or False
        old_frequency = target.frequency + self._frequency
        new_frequency = old_frequency + inst.frequency
        if new_frequency < target.min_frequency or new_frequency > target.max_frequency:
            raise ValueError(
                f"Cannot shift pulse channel frequency from '{old_frequency}' to "
                f"'{new_frequency}'"
            )

        self._frequency = self._frequency + inst.frequency
        shifted_nco_freq = target.baseband_if_frequency + self._frequency
        value = QbloxLegalisationPass.freq_as_steps(shifted_nco_freq)  # 1 MHZ <-> 4e6
        self.sequence_builder.set_freq(value)
        self.sequence_builder.upd_param(self.target_data.CONTROL_SEQUENCER_DATA.grid_time)
        self._phase_applied()

        self.ledger(self.target_data.CONTROL_SEQUENCER_DATA.grid_time)

    def shift_phase(self, inst: PhaseShift):
        """Shifts the NCO phase without taking any time.

        Emits only `set_ph_delta`, for immediate and register shifts alike. Q1 holds the
        change until the next `play`, `upd_param` or acquire applies it, and the phase only
        matters while something plays, so an `upd_param` here would only add time the IR
        doesn't have.

        If another phase update is still pending, it is applied first with `upd_param`,
        since two pending updates can overwrite rather than add (COMPILER-1810). A pending
        update is also applied before a `Synchronize` (see `synchronize`).

        Inside a sweep body the shift is applied straight away with a booked `upd_param`,
        as before this change. The body is emitted once but runs on every iteration, so an
        update left pending at the end of one iteration would meet the next iteration's
        updates, and timing fixes at the loop's edges conflict with static
        synchronisation inside it.
        """

        self._apply_pending_phase()
        if isinstance(inst.phase, Variable):
            ph_reg = self.alloc_mgr.registers[inst.phase.name]
            with self._modulo_reg(
                ph_reg, self.target_data.CONTROL_SEQUENCER_DATA.nco_max_phase_steps
            ) as iter_reg:
                self.sequence_builder.set_ph_delta(iter_reg)
        elif isinstance(inst.phase, Number):
            ph_imm = QbloxLegalisationPass.phase_as_steps(inst.phase)
            self.sequence_builder.set_ph_delta(ph_imm)
        else:
            raise ValueError(f"Expected a Variable or a Number but got {inst.phase}")
        self._phase_pending = True
        if self._sweep_depth:
            self._apply_pending_phase()

        if isinstance(inst.phase, Variable):
            self._accumulated_phase = None
        elif self._accumulated_phase is not None:
            self._accumulated_phase += inst.phase

    def reset_phase(self):
        """Resets the NCO phase without taking any time.

        Like a shift, it is applied by the next `play`, `upd_param` or acquire, after any
        phase update already pending.
        """

        self._apply_pending_phase()
        self.sequence_builder.reset_ph()
        self._phase_pending = True
        if self._sweep_depth:
            self._apply_pending_phase()
        self._accumulated_phase = 0.0

    def waveform(self, waveform: Waveform, target: PulseChannel):
        attr2var = {
            attr: var for attr, var in vars(waveform).items() if isinstance(var, Variable)
        }

        if isinstance(waveform, Pulse) and waveform.shape == PulseShapeType.SQUARE:
            if "width" in attr2var:
                pulse_width = attr2var["width"]
                pulse_width = self.alloc_mgr.registers[pulse_width.name]
                # TODO - Continue semantics: jump back to beginning of loop
            else:
                pulse_width = int(calculate_duration(waveform))
                if pulse_width < self.target_data.CONTROL_SEQUENCER_DATA.grid_time:
                    grid_time = self.target_data.CONTROL_SEQUENCER_DATA.grid_time
                    log.debug(
                        f"""
                        Minimum pulse width is {grid_time} ns with a resolution of {1} ns.
                        Please round up the width to at least {grid_time} nanoseconds.
                        This pulse will be ignored.
                        """
                    )
                    return

            if "amp" in attr2var:
                pulse_amp = attr2var["amp"]
                i_steps = self.alloc_mgr.registers[pulse_amp.name]
                q_steps = self.alloc_mgr.registers["zero"]
            else:
                pulse_amp = self._evaluate_square_pulse(waveform, target)
                i_steps = int(pulse_amp.real * self.target_data.Q1ASM_DATA.max_offset)
                q_steps = int(pulse_amp.imag * self.target_data.Q1ASM_DATA.max_offset)

            self.sequence_builder.set_awg_offs(i_steps, q_steps)
            if "width" in attr2var:
                self._upd_param_reg(pulse_width)
            else:
                self._upd_param_imm(pulse_width)
            self.sequence_builder.set_awg_offs(0, 0)
            self.sequence_builder.upd_param(
                self.target_data.CONTROL_SEQUENCER_DATA.grid_time
            )

            self.ledger(self.target_data.CONTROL_SEQUENCER_DATA.grid_time)

            pulse = None
            if (
                self._timeline is not None
                and isinstance(pulse_width, Number)
                and isinstance(pulse_amp, Number)
            ):
                pulse = np.ones(pulse_width, dtype=complex) * pulse_amp
        else:
            pulse = self._evaluate_waveform(waveform, target)
            pulse_width = pulse.size
            if pulse_width < self.target_data.CONTROL_SEQUENCER_DATA.grid_time:
                grid_time = self.target_data.CONTROL_SEQUENCER_DATA.grid_time
                log.debug(
                    f"""
                    Minimum pulse width is {grid_time} ns with a resolution of {1} ns.
                    Please round up the width to at least {grid_time} nanoseconds.
                    This pulse will be ignored.
                    """
                )
                return

            max_width = min(pulse_width, self.target_data.Q1ASM_DATA.max_wait_time)
            i_index, q_index = self._register_waveform(waveform, target, pulse)
            self.sequence_builder.play(i_index, q_index, max_width)
            self.wait_imm(pulse_width - max_width)

        self._phase_applied()
        self.ledger(pulse_width, pulse)

    def measure_acquire(
        self, measure: MeasurePulse, acquire: Acquire, target: PulseChannel
    ):
        """Regarding HW thresholding, `acquire.rotation` is in radians and
        `acquire.threshold` is uncorrected. (Exactly as they've been computed during measure
        block construction)

        Here at configuration time, we "legalise" these parameters to what Qblox requires:
            + `rotation` as degrees
            + `threshold` to be corrected by the integration length
        """

        is_square = measure.shape == PulseShapeType.SQUARE
        if is_square:
            # A square pulse is constant, so its samples are only needed for the timeline.
            pulse = None
            pulse_width = int(calculate_duration(measure))
        else:
            pulse = self._evaluate_waveform(measure, target)
            pulse_width = pulse.size
        delay_width = int(calculate_duration(Delay(acquire.channel, acquire.delay)))

        if pulse_width < self.target_data.CONTROL_SEQUENCER_DATA.grid_time:
            grid_time = self.target_data.CONTROL_SEQUENCER_DATA.grid_time
            log.debug(
                f"""
                Minimum pulse width is {grid_time} ns with a resolution of {1} ns.
                Please round up the width to at least {grid_time} nanoseconds.
                This pulse will be ignored.
                """
            )
            return

        if pulse_width < delay_width + self.target_data.CONTROL_SEQUENCER_DATA.grid_time:
            raise ValueError(
                "Expected pulse width >= delay width + "
                f"{self.target_data.CONTROL_SEQUENCER_DATA.grid_time} ns. Got pulse width "
                f"= {pulse_width} ns and delay width = {delay_width} ns."
            )

        name = f"{hash(acquire)}"
        num_bins = self.iter_bounds[name].count
        acq_bin = self.alloc_mgr.registers[name]
        acq_width = int(calculate_duration(acquire))
        acq_index = self._register_acquisition(acquire.output_variable, num_bins)
        self.sequencer_config.square_weight_acq.integration_length = acq_width
        self.sequencer_config.thresholded_acq.rotation = np.rad2deg(acquire.rotation)
        self.sequencer_config.thresholded_acq.threshold = acq_width * acquire.threshold

        i_steps, q_steps = None, None
        i_index, q_index = None, None
        if is_square:
            pulse_amp = self._evaluate_waveform(measure, target, num_samples=1)[0]
            i_steps = int(pulse_amp.real * self.target_data.Q1ASM_DATA.max_offset)
            q_steps = int(pulse_amp.imag * self.target_data.Q1ASM_DATA.max_offset)
            if self._timeline is not None:
                pulse = np.full(pulse_width, pulse_amp, dtype=complex)
        else:
            i_index, q_index = self._register_waveform(measure, target, pulse)

        with self._wrapper_pulse(
            delay_width, pulse_width, measure.shape, i_steps, q_steps, i_index, q_index
        ) as remaining_width:
            self._do_acquire(
                acquire.output_variable,
                acquire.filter,
                acq_index,
                acq_bin,
                remaining_width,
            )

        self._phase_applied()
        self.ledger(pulse_width, pulse)

    @staticmethod
    def synchronize(inst: Synchronize, contexts: dict):
        """Favours static time padding whenever possible, or else uses SYNC.

        Pending phase updates are applied first, with a booked `upd_param`. Otherwise the
        next phase update after the barrier would apply it, adding time on one channel
        after the padding was worked out, so channels aligned here would drift apart.

        TODO - Default to SYNC when Qblox supports finer grained SYNC groups
        """

        for target in inst.quantum_targets:
            contexts[target]._apply_pending_phase()

        is_static = all(
            contexts[target].has_static_duration for target in inst.quantum_targets
        )

        max_duration = (
            max((contexts[target].duration for target in inst.quantum_targets), default=0)
            if is_static
            else None
        )

        for target in inst.quantum_targets:
            cxt = contexts[target]
            if is_static:
                duration_offset = max_duration - cxt.duration
                cxt.wait_imm(duration_offset)
                cxt.ledger(duration_offset)
            else:
                cxt._accumulated_duration = None
                cxt.sequence_builder.wait_sync(
                    cxt.target_data.CONTROL_SEQUENCER_DATA.grid_time
                )
                cxt.ledger(cxt.target_data.CONTROL_SEQUENCER_DATA.grid_time)

    def device_update(self, du_inst: DeviceUpdate):
        if isinstance(du_inst.value, Variable):
            val_reg = self.alloc_mgr.registers[du_inst.value.name]
            if du_inst.attribute == "frequency":
                self.sequence_builder.set_freq(val_reg)
                self.sequence_builder.upd_param(
                    self.target_data.CONTROL_SEQUENCER_DATA.grid_time
                )
                self._phase_applied()

                self.ledger(self.target_data.CONTROL_SEQUENCER_DATA.grid_time)
            else:
                raise NotImplementedError(
                    f"Unsupported processing of attribute {du_inst.attribute} for "
                    f"instruction {du_inst}"
                )
        elif isinstance(du_inst.value, Number):
            if du_inst.attribute == "frequency":
                lo_freq, nco_freq = TILegalisationPass.decompose_freq(
                    du_inst.value, du_inst.target
                )
                freq_imm = QbloxLegalisationPass.freq_as_steps(nco_freq)
                self.sequence_builder.set_freq(freq_imm)
                self.sequence_builder.upd_param(
                    self.target_data.CONTROL_SEQUENCER_DATA.grid_time
                )
                self._phase_applied()

                self.ledger(self.target_data.CONTROL_SEQUENCER_DATA.grid_time)
            elif du_inst.attribute == "scale":
                pass
            else:
                raise NotImplementedError(
                    f"Unsupported processing of attribute {du_inst.attribute} for "
                    f"instruction {du_inst}"
                )
        else:
            raise ValueError(f"Expected a Variable or a Number but got {du_inst.value}")

    @staticmethod
    def enter_repeat(inst: Repeat, contexts: dict):
        iter_name = f"{hash(inst)}"
        for context in contexts.values():
            var_names = {n for (n, insts) in context.inits.items() if inst in insts}
            for name in var_names:
                register = context.alloc_mgr.registers[name]
                bound = context.iter_bounds[name]
                context.sequence_builder.move(
                    bound.start,
                    register,
                    f"Initialise register allocated for variable {name}",
                )

            grid_time = context.target_data.CONTROL_SEQUENCER_DATA.grid_time
            if context._phase_pending:
                # Apply a phase update from before the shot loop once, here. It isn't
                # booked: the `wait_sync` below realigns the channels.
                context.sequence_builder.upd_param(grid_time)
                context._phase_applied()

            label = context.alloc_mgr.labels[iter_name]
            context.sequence_builder.label(label)

            context.sequence_builder.wait_sync(grid_time, "Sync at the beginning of shot")
            # Apply the reset straight away, so it is never pending alongside the shot's
            # first phase shift. Every channel takes the same time here, so nothing moves
            # relative to anything else. Matches the experimental pipeline's shot start.
            context.reset_phase()
            context._apply_pending_phase()

    @staticmethod
    def exit_repeat(inst: Repeat, contexts: dict):
        iter_name = f"{hash(inst)}"
        for context in contexts.values():
            # A phase update left pending at the end of the shot is not applied here: the
            # next shot's `reset_ph` overrides it (checked on hardware).
            context.wait_imm(int(inst.passive_reset_time * 1e9))

            var_names = set(
                [n for (n, insts) in context.writes.items() if inst in insts]
                + [n for (n, insts) in context.reads.items() if inst in insts]
            )
            for name in var_names:
                register = context.alloc_mgr.registers[name]
                bound = context.iter_bounds[name]
                context.sequence_builder.add(
                    register,
                    bound.step,
                    register,
                    f"Increment register for variable {name}",
                )
                context.sequence_builder.nop()

            register = context.alloc_mgr.registers[iter_name]
            bound = context.iter_bounds[iter_name]
            label = context.alloc_mgr.labels[iter_name]
            context.sequence_builder.jlt(register, bound.end + bound.step, label)

    @staticmethod
    def enter_sweep(inst: Sweep, contexts: dict):
        iter_name = f"{hash(inst)}"
        # Phase updates are applied straight away inside a sweep, so nothing may be pending
        # when its body starts. If any channel has an update pending, give every channel a
        # booked `upd_param` here: it runs once, takes the same time on every channel, and
        # is booked before any synchronisation inside the body is worked out.
        if any(context._phase_pending for context in contexts.values()):
            for context in contexts.values():
                grid_time = context.target_data.CONTROL_SEQUENCER_DATA.grid_time
                context.sequence_builder.upd_param(grid_time)
                context.ledger(grid_time)
                context._phase_applied()

        for context in contexts.values():
            var_names = {n for (n, insts) in context.inits.items() if inst in insts}
            for name in var_names:
                register = context.alloc_mgr.registers[name]
                bound = context.iter_bounds[name]
                context.sequence_builder.move(
                    bound.start,
                    register,
                    f"Initialise register allocated for variable {name}",
                )

            context._sweep_depth += 1
            label = context.alloc_mgr.labels[iter_name]
            context.sequence_builder.label(label)

    @staticmethod
    def exit_sweep(inst: Sweep, contexts: dict):
        iter_name = f"{hash(inst)}"
        for context in contexts.values():
            context._sweep_depth -= 1
            var_names = set(
                [n for (n, insts) in context.writes.items() if inst in insts]
                + [n for (n, insts) in context.reads.items() if inst in insts]
            )
            for name in var_names:
                register = context.alloc_mgr.registers[name]
                bound = context.iter_bounds[name]
                context.sequence_builder.add(
                    register,
                    bound.step,
                    register,
                    f"Increment register for variable {name}",
                )
                context.sequence_builder.nop()

            register = context.alloc_mgr.registers[iter_name]
            bound = context.iter_bounds[iter_name]
            label = context.alloc_mgr.labels[iter_name]
            context.sequence_builder.jlt(register, bound.end + bound.step, label)


class AbstractQbloxBackend(AllocatingBackend[QbloxProgram]):
    def __init__(self, model: QuantumHardwareModel, pipeline: PassManager = None):
        super().__init__(model=model, pipeline=pipeline)
        self.allocations: dict[int, dict[str, int]] = defaultdict(dict)

    def _do_emit(
        self,
        triage_result: TriageResult,
        binding_result: BindingResult,
        precodegen_result: PreCodegenResult,
        cfg_result: CFGResult,
        ignore_empty=True,
        enable_timeline_debug_info: bool = False,
    ) -> QbloxProgram:
        rw_results: dict[PulseChannel, ReadWriteResult] = binding_result.rw_results
        iter_bound_results: dict[PulseChannel, dict[str, IterBound]] = (
            binding_result.iter_bound_results
        )
        alloc_mgrs: dict[PulseChannel, AllocationManager] = precodegen_result.alloc_mgrs

        with ExitStack() as stack:
            contexts = {
                t: stack.enter_context(
                    QbloxContext(
                        rw_result=rw_results[t],
                        iter_bounds=iter_bound_results[t],
                        alloc_mgr=alloc_mgrs[t],
                        enable_timeline_debug_info=enable_timeline_debug_info,
                    )
                )
                for t in triage_result.target_map
            }
            QbloxCFGWalker(contexts).run(cfg_result.cfg)

        try:
            packages = {}
            contexts_to_consider = {
                target: context
                for target, context in contexts.items()
                if not context.is_empty() or not ignore_empty
            }
            self.allocations = self.allocate_bipartite(list(contexts_to_consider.keys()))
            for target, context in contexts_to_consider.items():
                slot_idx = target.physical_channel.slot_idx
                seq_idx = self.allocations[slot_idx][target.full_id()]
                packages[target.full_id()] = context.create_package(
                    target, seq_idx, slot_idx
                )
            _check_shared_lo_conflicts(packages.values())
            return QbloxProgram(
                packages=packages,
                driver_version=TARGET_DATA.driver_version,
                fw_version=TARGET_DATA.fw_version,
                # TODO(COMPILER-1455, COMPILER-1456): Temporary static default. Replace
                # with the inferred theoretical execution-duration bound once available.
                timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
            )
        finally:
            self.allocations.clear()


class QbloxBackend1(AbstractQbloxBackend):
    def emit(
        self,
        ir: InstructionBuilder,
        res_mgr: ResultManager,
        met_mgr: MetricsManager,
        ignore_empty: bool = True,
        compiler_config: CompilerConfig | None = None,
        **kwargs,
    ) -> Executable[QbloxProgram]:
        # Timelines are only needed for debugging and visualisation, so only record them
        # when debug info is enabled on the compiler config.
        enable_timeline_debug_info = _debug_info_enabled(compiler_config)
        triage_result = res_mgr.lookup_by_type(TriageResult)
        device_updates = triage_result.device_updates
        quantum_instructions = triage_result.quantum_instructions
        sweeps = triage_result.sweeps
        switerator = SweepIterator.from_sweeps(sweeps)
        dinjectors = DeviceInjectors(device_updates)

        binding_result = res_mgr.lookup_by_type(BindingResult)
        scoping_result = next(
            iter(binding_result.scoping_results.values()), ScopingResult()
        )
        scopes = [(s, e) for (s, e) in scoping_result.scope2symbols if s in sweeps]

        ScopePeeling().run(ir, res_mgr, met_mgr, scopes=scopes)
        # TODO - Pass infrastructural improvements [COMPILER-849]
        # res_mgr.mark_as_dirty(triage_result, binding_result)

        programs: list[QbloxProgram] = []
        try:
            dinjectors.inject()
            while not switerator.is_finished():
                switerator.do_sweep(quantum_instructions)
                inner_res_mgr = ResultManager()
                inner_met_mgr = MetricsManager()
                (PassManager() | TriagePass() | BindingPass()).run(
                    ir, inner_res_mgr, inner_met_mgr, enable_hw_averaging=True
                )
                self.pipeline.run(
                    ir,
                    inner_res_mgr,
                    inner_met_mgr,
                    compiler_config=compiler_config,
                    **kwargs,
                )

                inner_triage_result = inner_res_mgr.lookup_by_type(TriageResult)
                inner_binding_result = inner_res_mgr.lookup_by_type(BindingResult)
                inner_precodegen_result = inner_res_mgr.lookup_by_type(PreCodegenResult)
                inner_cfg_result = inner_res_mgr.lookup_by_type(CFGResult)
                program = self._do_emit(
                    inner_triage_result,
                    inner_binding_result,
                    inner_precodegen_result,
                    inner_cfg_result,
                    ignore_empty,
                    enable_timeline_debug_info,
                )
                programs.append(program)
        finally:
            switerator.revert(triage_result.quantum_instructions)
            dinjectors.revert()

        acquires = binding_result.acquire_data_map
        # The Executable holds pydantic Assigns, so convert the legacy ones.
        assigns = [Assign._from_legacy(assign) for assign in triage_result.assigns]
        return_vars = set(next(iter(triage_result.returns)).variables)
        shots = (
            sum((repeat.repeat_count for repeat in triage_result.repeats), 0)
            if triage_result.repeats
            else None
        )

        return Executable[QbloxProgram](
            programs=programs,
            acquires=acquires,
            assigns=assigns,
            returns=return_vars,
            shots=shots,
            calibration_id=self.model.calibration_id,
        )


class QbloxBackend2(AbstractQbloxBackend):
    def emit(
        self,
        ir: InstructionBuilder,
        res_mgr: ResultManager,
        met_mgr: MetricsManager,
        ignore_empty: bool = True,
        compiler_config: CompilerConfig | None = None,
        **kwargs,
    ) -> Executable[QbloxProgram]:
        # Timelines are only needed for debugging and visualisation, so only record them
        # when debug info is enabled on the compiler config.
        enable_timeline_debug_info = _debug_info_enabled(compiler_config)
        triage_result = res_mgr.lookup_by_type(TriageResult)
        device_updates = triage_result.device_updates

        remaining, static_dus = partition(
            lambda inst: inst in device_updates and not isinstance(inst.value, Variable),
            ir.instructions,
        )
        remaining, static_dus = list(remaining), list(static_dus)
        dinjectors = DeviceInjectors(static_dus)

        ir.instructions = remaining
        triage_result.device_updates = [
            inst for inst in device_updates if inst not in static_dus
        ]
        # TODO - Pass infrastructural improvements [COMPILER-849]
        # res_mgr.mark_as_dirty(triage_result)

        programs: list[QbloxProgram] = []
        try:
            dinjectors.inject()
            self.pipeline.run(
                ir, res_mgr, met_mgr, compiler_config=compiler_config, **kwargs
            )

            triage_result = res_mgr.lookup_by_type(TriageResult)
            binding_result = res_mgr.lookup_by_type(BindingResult)
            precodegen_result = res_mgr.lookup_by_type(PreCodegenResult)
            cfg_result = res_mgr.lookup_by_type(CFGResult)
            program = self._do_emit(
                triage_result,
                binding_result,
                precodegen_result,
                cfg_result,
                ignore_empty,
                enable_timeline_debug_info,
            )
            programs.append(program)
        finally:
            dinjectors.revert()

        acquires = binding_result.acquire_data_map
        # The Executable holds pydantic Assigns, so convert the legacy ones.
        assigns = [Assign._from_legacy(assign) for assign in triage_result.assigns]
        return_vars = set(next(iter(triage_result.returns)).variables)
        shots = (
            sum((repeat.repeat_count for repeat in triage_result.repeats), 0)
            if triage_result.repeats
            else None
        )

        return Executable[QbloxProgram](
            programs=programs,
            acquires=acquires,
            assigns=assigns,
            returns=return_vars,
            shots=shots,
            calibration_id=self.model.calibration_id,
        )


class QbloxCFGWalker(DfsTraversal):
    def __init__(self, contexts: dict[PulseChannel, QbloxContext]):
        super().__init__()
        self.contexts = contexts

    def enter(self, block):
        iterator = block.iterator()
        while (inst := next(iterator, None)) is not None:
            if isinstance(inst, Sweep):
                QbloxContext.enter_sweep(inst, self.contexts)
            elif isinstance(inst, Repeat):
                QbloxContext.enter_repeat(inst, self.contexts)
            elif isinstance(inst, QuantumInstruction):
                if isinstance(inst, PostProcessing):
                    continue
                elif isinstance(inst, Synchronize):
                    QbloxContext.synchronize(inst, self.contexts)
                    continue

                for target in inst.quantum_targets:
                    context = self.contexts[target]
                    if isinstance(inst, DeviceUpdate):
                        context.device_update(inst)
                    elif isinstance(inst, PhaseReset):
                        context.reset_phase()
                    elif isinstance(inst, MeasurePulse):
                        next_inst = next(iterator, None)
                        if next_inst is None or not isinstance(next_inst, Acquire):
                            raise ValueError(
                                "Found a MeasurePulse but no Acquire instruction followed"
                            )

                        context.measure_acquire(inst, next_inst, target)
                    elif isinstance(inst, Waveform):
                        context.waveform(inst, target)
                    elif isinstance(inst, Delay):
                        context.delay(inst)
                    elif isinstance(inst, PhaseShift):
                        context.shift_phase(inst)
                    elif isinstance(inst, FrequencyShift):
                        context.shift_frequency(inst, target)
                    elif isinstance(inst, Id):
                        context.id()

    def exit(self, block):
        iterator = block.iterator()
        while (inst := next(iterator, None)) is not None:
            if isinstance(inst, Repeat):
                QbloxContext.exit_repeat(inst, self.contexts)
            elif isinstance(inst, Sweep):
                QbloxContext.exit_sweep(inst, self.contexts)
