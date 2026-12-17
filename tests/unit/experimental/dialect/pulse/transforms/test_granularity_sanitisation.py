# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
import numpy as np
import pytest
from xdsl.context import Context
from xdsl.dialects.arith import ConstantOp as ArithConstantOp
from xdsl.dialects.builtin import BoolAttr, StringAttr, i1
from xdsl.dialects.func import ReturnOp
from xdsl.dialects.scf import IfOp
from xdsl.ir import Block, Region

from qat.experimental.dialect.pulse.ir.attributes import (
    FrequencyAttr,
    SampledWaveformAttr,
    TimeAttr,
)
from qat.experimental.dialect.pulse.ir.ops import ConstantOp, CreateFrameOp, PulseOp
from qat.experimental.dialect.pulse.ir.types import TimeType, WaveformType
from qat.experimental.dialect.pulse.transforms.granularity_sanitisation import (
    ApplyGranularitySanitisation,
)
from qat.experimental.system_data.pulse.constraints import PulseLevelConstraints

from tests.unit.experimental.dialect.pulse.helpers import build_readout_region
from tests.unit.utils.ir import build_module_from_ops


def create_drive_pulse(target: ConstantOp) -> tuple[CreateFrameOp, PulseOp]:
    """Creates a drive frame and pulse for the given pulse target.

    :param target: The pulse duration or waveform constant to pulse.
    :returns: A frame and pulse operation using the provided target.
    """

    frame = CreateFrameOp(ConstantOp(FrequencyAttr(5.0e9)), StringAttr("drive"))
    pulse = PulseOp(frame, target)
    return frame, pulse


def constraints_with_granularity(granularity_ps: int) -> PulseLevelConstraints:
    """Builds pulse-level constraints carrying the given granularity.

    :param granularity_ps: Granularity in picoseconds.
    :returns: Constraints with the specified granularity in picoseconds.
    """

    return PulseLevelConstraints(ports={}, granularity_ps=granularity_ps)


class TestGranularitySanitisation:
    """Tests for the :class:`GranularitySanitisation` pass."""

    @pytest.mark.parametrize("seed", [1, 2, 3, 4])
    def test_waveform_constant_sanitisation(self, seed: int) -> None:
        rng = np.random.default_rng(seed)

        supersampling = rng.integers(3, 10)
        granularity = rng.integers(2, 10) * supersampling * 1_000
        sampled_time = granularity // supersampling

        num_samples = rng.integers(1, 100) * supersampling
        extra_samples = rng.integers(1, supersampling - 1)
        waveform_array = np.ones(num_samples + extra_samples, dtype=complex)
        time_width = len(waveform_array) * sampled_time

        const_waveform = ConstantOp(
            SampledWaveformAttr(
                waveform_array,
                TimeAttr(time_width),
                TimeAttr(sampled_time),
            ),
            WaveformType(),
        )

        assert (const_waveform.fold()[0].literal_value == waveform_array).all()
        assert len(const_waveform.fold()[0].literal_value) == num_samples + extra_samples

        frame, pulse = create_drive_pulse(const_waveform)

        module = build_module_from_ops([const_waveform, frame, pulse])

        pass_instance = ApplyGranularitySanitisation(
            constraints_with_granularity(granularity)
        )
        pass_instance.apply(Context(), module)

        constant_ops = [
            node
            for node in module.walk()
            if isinstance(node, ConstantOp) and node.result.type == WaveformType()
        ]

        assert len(constant_ops) == 1
        assert (
            constant_ops[0].fold()[0].width.literal_value
            == np.ceil(time_width / granularity) * granularity
        )
        assert len(constant_ops[0].fold()[0].literal_value) == (num_samples + supersampling)

    def test_valid_time_constant_sanitisation_no_change(self) -> None:
        granularity = 2_000
        time_val = 16_000
        time = TimeAttr(time_val)
        const_time = ConstantOp(time, TimeType())

        frame, pulse = create_drive_pulse(const_time)
        module = build_module_from_ops([const_time, frame, pulse])

        pass_instance = ApplyGranularitySanitisation(
            constraints_with_granularity(granularity)
        )
        _, new_module = pass_instance.apply_to_clone(Context(), module)

        assert module.is_structurally_equivalent(new_module)

        pass_instance = ApplyGranularitySanitisation(
            constraints_with_granularity(granularity)
        )
        pass_instance.apply(Context(), module)

        constant_ops = [
            node
            for node in module.walk()
            if isinstance(node, ConstantOp) and node.result.type == TimeType()
        ]

        assert len(constant_ops) == 1
        assert constant_ops[0].fold()[0].literal_value == time_val

    def test_invalid_time_constant_sanitisation_changed(self) -> None:
        granularity = 2_000
        time_val = 17_000
        new_time_val = 18_000
        time = TimeAttr(time_val)
        const_time = ConstantOp(time, TimeType())

        frame, pulse = create_drive_pulse(const_time)
        module = build_module_from_ops([const_time, frame, pulse])

        pass_instance = ApplyGranularitySanitisation(
            constraints_with_granularity(granularity)
        )
        _, new_module = pass_instance.apply_to_clone(Context(), module)

        assert not module.is_structurally_equivalent(new_module)

        pass_instance = ApplyGranularitySanitisation(
            constraints_with_granularity(granularity)
        )
        pass_instance.apply(Context(), module)

        constant_ops = [
            node
            for node in module.walk()
            if isinstance(node, ConstantOp) and node.result.type == TimeType()
        ]

        assert len(constant_ops) == 1
        assert constant_ops[0].fold()[0].literal_value == new_time_val

    def test_large_time_constant_sanitisation_uses_exact_picosecond_remainder(self):
        granularity = 2
        time_val = 2**53 + 1
        expected_time = time_val + 1
        const_time = ConstantOp(TimeAttr(time_val), TimeType())

        frame, pulse = create_drive_pulse(const_time)
        module = build_module_from_ops([const_time, frame, pulse])

        ApplyGranularitySanitisation(constraints_with_granularity(granularity)).apply(
            Context(), module
        )

        constant_ops = [
            node
            for node in module.walk()
            if isinstance(node, ConstantOp) and node.result.type == TimeType()
        ]

        assert len(constant_ops) == 1
        assert constant_ops[0].fold()[0].literal_value == expected_time

    def test_valid_waveform_constant_sanitisation_no_change(self) -> None:
        granularity = 2_000
        sampled_time = 1_000
        time_width = 16_000
        waveform_array = np.ones(16, dtype=complex)

        const_waveform = ConstantOp(
            SampledWaveformAttr(
                waveform_array,
                TimeAttr(time_width),
                TimeAttr(sampled_time),
            ),
            WaveformType(),
        )

        frame, pulse = create_drive_pulse(const_waveform)
        module = build_module_from_ops([const_waveform, frame, pulse])

        pass_instance = ApplyGranularitySanitisation(
            constraints_with_granularity(granularity)
        )
        _, new_module = pass_instance.apply_to_clone(Context(), module)

        assert module.is_structurally_equivalent(new_module)

        pass_instance = ApplyGranularitySanitisation(
            constraints_with_granularity(granularity)
        )
        pass_instance.apply(Context(), module)

        constant_ops = [
            node
            for node in module.walk()
            if isinstance(node, ConstantOp) and node.result.type == WaveformType()
        ]

        assert len(constant_ops) == 1

        sanitised_waveform = constant_ops[0].fold()[0]

        assert sanitised_waveform.width.literal_value == time_width
        assert sanitised_waveform.sample_time.literal_value == sampled_time
        np.testing.assert_array_equal(sanitised_waveform.literal_value, waveform_array)

    def test_time_constant_sanitisation_in_nested_region(self) -> None:
        granularity = 2_000
        condition = ArithConstantOp(BoolAttr(False, value_type=1), i1)
        const_time = ConstantOp(TimeAttr(17_000), TimeType())
        frame, pulse = create_drive_pulse(const_time)
        true_block = Block([const_time, frame, pulse])
        true_region = Region(true_block)
        if_op = IfOp(condition, [], true_region)
        module = build_module_from_ops([condition, if_op])

        pass_instance = ApplyGranularitySanitisation(
            constraints_with_granularity(granularity)
        )
        pass_instance.apply(Context(), module)

        constant_ops = [
            node
            for node in module.walk()
            if isinstance(node, ConstantOp) and node.result.type == TimeType()
        ]

        assert len(constant_ops) == 1

        sanitised_time = constant_ops[0].fold()[0]

        assert sanitised_time.value.data == 18_000

    @pytest.mark.parametrize("time_val_ns", [3, 5, 15, 17, 99])
    def test_time_constant_sanitisation_modified_time_data_upon_invalid_time(
        self, time_val_ns: int
    ) -> None:
        granularity = 2_000
        time_val = time_val_ns * 1_000
        time = TimeAttr(time_val)
        const_time = ConstantOp(time, TimeType())

        frame, pulse = create_drive_pulse(const_time)
        module = build_module_from_ops([const_time, frame, pulse])

        pass_instance = ApplyGranularitySanitisation(
            constraints_with_granularity(granularity)
        )
        pass_instance.apply(Context(), module)

        constant_ops = [
            node
            for node in module.walk()
            if isinstance(node, ConstantOp) and node.result.type == TimeType()
        ]

        assert len(constant_ops) == 1
        assert constant_ops[0].result.type == TimeType()

        sanitised_time = constant_ops[0].fold()[0]
        expected_time = np.ceil(time_val / granularity) * granularity

        assert sanitised_time.literal_value == expected_time
        assert sanitised_time.literal_value > time_val


class TestParallelRegion:
    """Tests that granularity sanitisation applies inside a ``pulse.parallel`` region as it
    does outside."""

    def test_rounds_times_and_waveform_used_in_region(self) -> None:
        """The waveform, wait and acquisition durations used in the region are rounded up to
        the granularity."""

        granularity = 2_000
        frequency = ConstantOp(FrequencyAttr(6.8e9))
        frame = CreateFrameOp(frequency, StringAttr("measure"))
        waveform = ConstantOp(
            SampledWaveformAttr(
                np.ones(17, dtype=complex), TimeAttr(17_000), TimeAttr(1_000)
            ),
            WaveformType(),
        )
        delay = ConstantOp(TimeAttr(17_000), TimeType())
        duration = ConstantOp(TimeAttr(33_000), TimeType())
        parallel = build_readout_region(
            frame.result, waveform.result, delay.result, duration.result, False
        )
        module = build_module_from_ops(
            [frequency, frame, waveform, delay, duration, parallel, ReturnOp()]
        )

        ApplyGranularitySanitisation(constraints_with_granularity(granularity)).apply(
            Context(), module
        )
        module.verify()

        pulse, wait, acquire, _ = parallel.body.block.ops
        assert pulse.waveform.owner.fold()[0].width.literal_value == 18_000
        assert wait.duration.owner.fold()[0].literal_value == 18_000
        assert acquire.duration.owner.fold()[0].literal_value == 34_000
