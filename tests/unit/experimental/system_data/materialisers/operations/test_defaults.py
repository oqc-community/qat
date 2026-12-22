# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

import json
from functools import partial

import numpy as np
import pytest

from qat.experimental.system_data.canonical.operation_ids import split_operation_id
from qat.experimental.system_data.canonical.schema import (
    AcquireOperationStepData,
    AttributeEntry,
    DelayOperationStepData,
    ErrorOperationStepData,
    OperationBinaryExprData,
    OperationComparisonPredicateData,
    OperationData,
    OperationModeReferenceData,
    OperationNamedConstantData,
    OperationParameterData,
    OperationReferenceStepData,
    OperationUnaryExprData,
    OperationVariantData,
    PhaseSetOperationStepData,
    PhaseShiftOperationStepData,
    PulseOperationStepData,
    QubitSyncOperationStepData,
    ResetData,
    SyncOperationStepData,
)
from qat.experimental.system_data.materialisers.boundary import materialise
from qat.experimental.system_data.materialisers.operations.defaults import (
    DefaultOperationBuilder,
    _resolve_reset_methods,
    make_ccnot_operation,
    make_cnot_operation,
    make_cswap_operation,
    make_cy_operation,
    make_cz_operation,
    make_ddrop_reset_operation,
    make_default_operations,
    make_ecr_operation,
    make_had_operation,
    make_initiate_operation,
    make_measure_operation,
    make_passive_reset_operation,
    make_reset_operation,
    make_rx_gate,
    make_ry_gate,
    make_rz_gate,
    make_s_operation,
    make_sdg_operation,
    make_swap_operation,
    make_sx_operation,
    make_sxdg_operation,
    make_t_operation,
    make_tdg_operation,
    make_u_gate,
    make_x_gate,
    make_x_pi_2_operation,
    make_x_pi_operation,
    make_y_gate,
    make_z_gate,
    make_zx_operation,
    make_zx_pi_4_tones_operation,
)
from qat.model.loaders.purr import EchoModelLoader


def _gate_body(variant: OperationVariantData, *qubit_ids: str) -> tuple:
    """Check a native variant starts and ends with a qubit sync, and return its middle.

    The syncs must be on ``qubit_ids``, by default just ``q0``.
    """
    sync = QubitSyncOperationStepData(qubit_ids=frozenset(qubit_ids or ("q0",)))
    first, *body, last = variant.operation_steps
    assert first == sync
    assert last == sync
    return tuple(body)


# ── Expected operation-set constants ─────────────────────────────────────────

_SINGLE_QUBIT_PUBLIC_IDS = frozenset(
    {
        "z",
        "x",
        "y",
        "u3",
        "h",
        "sx",
        "sxdg",
        "s",
        "sdg",
        "t",
        "tdg",
        "rx",
        "ry",
        "rz",
        "u1",
        "u2",
        "id",
        "delay",
        "measure",
        "initiate",
        "reset",
    }
)
_SINGLE_QUBIT_PRIVATE_IDS = frozenset({"x_pi_2", "x_pi", "passive_reset"})
_SINGLE_QUBIT_ALL_IDS = _SINGLE_QUBIT_PUBLIC_IDS | _SINGLE_QUBIT_PRIVATE_IDS

_PI_OVER_2 = OperationBinaryExprData(
    op="div", left=OperationNamedConstantData(name="pi"), right=2
)
_NEG_PI_OVER_2 = OperationUnaryExprData(op="neg", operand=_PI_OVER_2)


def _coupling_ids(target: str) -> frozenset[str]:
    return frozenset({f"zx_{target}", f"ecr_{target}", f"cnot_{target}", f"cz_{target}"})


def _target_ids(control: str) -> frozenset[str]:
    return frozenset({f"zx_pi_4_tones_{control}"})


# ── Cross-gate parametrized sweeps ────────────────────────────────────────────


@pytest.mark.parametrize(
    "make_fn, expected_id, expected_kind, expected_interface",
    [
        (make_x_pi_2_operation, "x_pi_2", "primitive", "private"),
        (make_x_pi_operation, "x_pi", "primitive", "private"),
        (make_z_gate, "z", "gate", "public"),
        (partial(make_x_gate, "q0"), "x", "native", "public"),
        (make_y_gate, "y", "gate", "public"),
        (make_u_gate, "u3", "gate", "public"),
        (make_had_operation, "h", "gate", "public"),
        (partial(make_sx_operation, "q0"), "sx", "native", "public"),
        (make_sxdg_operation, "sxdg", "gate", "public"),
        (make_s_operation, "s", "gate", "public"),
        (make_sdg_operation, "sdg", "gate", "public"),
        (make_t_operation, "t", "gate", "public"),
        (make_tdg_operation, "tdg", "gate", "public"),
        (partial(make_measure_operation, "q0"), "measure", "native", "public"),
        (partial(make_initiate_operation, "q0"), "initiate", "native", "public"),
        (partial(make_reset_operation, "q0"), "reset", "native", "public"),
        (
            lambda: make_passive_reset_operation(duration_ps=1_000_000_000),
            "passive_reset",
            "primitive",
            "private",
        ),
        (make_ddrop_reset_operation, "ddrop_reset", "primitive", "private"),
    ],
)
def test_operation_basic_properties(
    make_fn, expected_id, expected_kind, expected_interface
):
    """Verify that each operation returns the expected id, kind, and interface."""
    op = make_fn()
    assert op.id == expected_id
    assert op.kind == expected_kind
    assert op.interface == expected_interface


@pytest.mark.parametrize(
    "make_fn",
    [
        make_x_pi_2_operation,
        make_x_pi_operation,
        make_z_gate,
        make_u_gate,
        make_had_operation,
        partial(make_sx_operation, "q0"),
        make_sxdg_operation,
        make_s_operation,
        make_sdg_operation,
        make_t_operation,
        make_tdg_operation,
        partial(make_measure_operation, "q0"),
        partial(make_initiate_operation, "q0"),
        lambda: make_passive_reset_operation(duration_ps=1_000_000_000),
        make_ddrop_reset_operation,
    ],
)
def test_single_variant_operations_are_unconditional(make_fn):
    """Verify that fixed-structure operations produce exactly one unconditional variant
    (when=None)."""
    op = make_fn()
    assert len(op.variants) == 1
    assert op.variants[0].when is None


# ── Internal helper unit tests ────────────────────────────────────────────────


def test_resolve_reset_methods_falls_back_to_first_type_when_no_passive_or_default():
    """When no matching default and no passive method present, the first method type is
    used."""
    reset_methods = (ResetData(type="ddrop", operation_name="ddrop_reset", attributes=()),)
    _, resolved_default = _resolve_reset_methods(reset_methods, None)
    assert resolved_default == "ddrop"


@pytest.mark.parametrize(
    "make_fn",
    [
        make_had_operation,
        partial(make_sx_operation, "q0"),
        make_sxdg_operation,
        make_s_operation,
        make_sdg_operation,
        make_t_operation,
        make_tdg_operation,
        partial(make_measure_operation, "q0"),
        partial(make_initiate_operation, "q0"),
    ],
)
def test_derived_operations_have_no_parameters(make_fn):
    """Verify that alias gates that delegate with a fixed angle expose no parameters of
    their own."""
    assert make_fn().parameters == ()


@pytest.mark.parametrize(
    "make_fn, base_op",
    [
        (make_sxdg_operation, "rx"),
        (make_s_operation, "rz"),
        (make_sdg_operation, "rz"),
        (make_t_operation, "rz"),
        (make_tdg_operation, "rz"),
    ],
)
def test_clifford_t_gate_delegates_to_base(make_fn, base_op):
    """Verify that Clifford/T alias gates delegate to their base rotation operation with a
    theta argument."""
    (step,) = make_fn().variants[0].operation_steps
    assert isinstance(step, OperationReferenceStepData)
    assert step.operation_id == base_op
    assert len(step.arguments) == 1
    assert step.arguments[0][0] == "theta"


@pytest.mark.parametrize(
    "make_fn, expected_sign",
    [
        (make_sxdg_operation, "negative"),
        (make_s_operation, "positive"),
        (make_sdg_operation, "negative"),
        (make_t_operation, "positive"),
        (make_tdg_operation, "negative"),
    ],
)
def test_clifford_t_gate_theta_sign(make_fn, expected_sign):
    """Verify that dagger variants use a negated theta and standard variants use a positive
    theta."""
    (step,) = make_fn().variants[0].operation_steps
    theta = step.arguments[0][1]
    if expected_sign == "positive":
        assert not isinstance(theta, OperationUnaryExprData)
    else:
        assert isinstance(theta, OperationUnaryExprData) and theta.op == "neg"


@pytest.mark.parametrize(
    "make_fn, expected_id",
    [
        (lambda: make_swap_operation("q1"), "swap_q1"),
        (lambda: make_cy_operation("q1"), "cy_q1"),
        (lambda: make_ccnot_operation("q1", "q2"), "ccnot_q1_q2"),
        (lambda: make_cswap_operation("q1", "q2"), "cswap_q1_q2"),
    ],
)
def test_stub_operation_has_error_step(make_fn, expected_id):
    """Each not-yet-implemented stub returns OperationData with an ErrorOperationStepData
    variant."""
    op = make_fn()
    assert op.id == expected_id
    assert len(op.variants) == 1
    (step,) = op.variants[0].operation_steps
    assert isinstance(step, ErrorOperationStepData)
    assert step.error_type == "NotImplementedError"


# ── Pulse primitives ──────────────────────────────────────────────────────────


class TestXPi2Operation:
    @pytest.fixture(scope="class")
    def op(self):
        return make_x_pi_2_operation()

    def test_fires_drive_mode(self, op):
        """Verify that X(π/2) emits a pulse on the drive mode using the x_pi_2 waveform
        definition."""
        (step,) = op.variants[0].operation_steps
        assert isinstance(step, PulseOperationStepData)
        assert step.mode_id == "drive"
        assert step.waveform_definition == "x_pi_2"


class TestXPiOperation:
    @pytest.fixture(scope="class")
    def op(self):
        return make_x_pi_operation()

    def test_fires_drive_mode(self, op):
        """Verify that X(π) emits a pulse on the drive mode using the x_pi waveform
        definition."""
        (step,) = op.variants[0].operation_steps
        assert isinstance(step, PulseOperationStepData)
        assert step.mode_id == "drive"
        assert step.waveform_definition == "x_pi"


# ── Rz gate ───────────────────────────────────────────────────────────────────


class TestRzGate:
    @pytest.fixture(scope="class")
    def op(self):
        return make_rz_gate("q0")

    @pytest.fixture(scope="class")
    def op_one_control(self):
        return make_rz_gate("q0", control_qubit_ids=("q1",))

    @pytest.fixture(scope="class")
    def op_two_controls(self):
        return make_rz_gate("q0", control_qubit_ids=("q1", "q2"))

    def test_fires_drive_mode_as_phase_shift(self, op):
        """Verify that the bare rz gate emits a single drive-mode
        PhaseShiftOperationStepData."""
        (step,) = _gate_body(op.variants[0])
        assert isinstance(step, PhaseShiftOperationStepData)
        assert step.mode_ref == OperationModeReferenceData(mode_id="drive")

    def test_has_optional_theta_defaulting_to_pi(self, op):
        """Verify that rz has a single optional theta parameter whose default value is π."""
        assert len(op.parameters) == 1
        p = op.parameters[0]
        assert p.name == "theta"
        assert p.optional is True
        assert isinstance(p.default_value, OperationNamedConstantData)
        assert p.default_value.name == "pi"

    def test_control_adds_its_cr_and_crc_shifts(self, op_one_control):
        """Verify that a control qubit adds phase shifts on the CR and CRC modes it drives
        this qubit through, both owned by this qubit."""
        modes = [step.mode_ref for step in _gate_body(op_one_control.variants[0])]
        assert modes == [
            OperationModeReferenceData(mode_id="drive"),
            OperationModeReferenceData(mode_id="q1.cross_resonance"),
            OperationModeReferenceData(mode_id="q1.cross_resonance_cancellation"),
        ]

    def test_two_controls_step_count(self, op_two_controls):
        """Verify that rz with two controls emits 5 shifts: drive + 2×(CR + CRC)."""
        assert len(_gate_body(op_two_controls.variants[0])) == 5

    def test_all_steps_are_local_phase_shifts(self, op_two_controls):
        """Verify that every step is a phase shift on a mode of the owning qubit."""
        for step in _gate_body(op_two_controls.variants[0]):
            assert isinstance(step, PhaseShiftOperationStepData)
            assert step.mode_ref.qubit_id is None


# ── Rx gate ───────────────────────────────────────────────────────────────────


class TestXGate:
    def test_plays_one_x_pi(self):
        """``x`` is native: one ``x_pi`` where the qubit plays it."""
        (variant,) = make_x_gate("q0").variants
        assert variant.when is None
        assert [s.operation_id for s in _gate_body(variant)] == ["x_pi"]

    def test_without_x_pi_is_a_gate_calling_sx_twice(self):
        """Without a calibrated ``x_pi``, ``x`` is a gate calling ``sx`` twice."""
        op = make_x_gate("q0", has_x_pi=False)
        assert op.kind == "gate"
        (variant,) = op.variants
        assert variant.when is None
        assert [s.operation_id for s in variant.operation_steps] == ["sx", "sx"]


class TestSxGate:
    def test_plays_one_x_pi_2(self):
        """``sx`` is native: one ``x_pi_2``."""
        (step,) = _gate_body(make_sx_operation("q0").variants[0])
        assert isinstance(step, OperationReferenceStepData)
        assert (step.operation_id, step.arguments) == ("x_pi_2", ())


class TestRxGate:
    @pytest.fixture(scope="class")
    def op(self):
        return make_rx_gate()

    def test_has_optional_theta_defaulting_to_pi(self, op):
        """Verify that rx has a single optional theta parameter whose default value is π."""
        p = op.parameters[0]
        assert p.name == "theta"
        assert p.optional is True
        assert isinstance(p.default_value, OperationNamedConstantData)
        assert p.default_value.name == "pi"

    def test_has_five_variants(self, op):
        """Rx has its ±π/2 and ±π variants and the U fallback, whatever X(π) plays."""
        assert len(op.variants) == 5

    def test_first_four_variants_test_the_angle_only(self, op):
        """The angle decides the variant; X makes the X(π) pulse choice."""
        for variant in op.variants[:4]:
            assert isinstance(variant.when, OperationComparisonPredicateData)
            assert variant.when.op == "isclose"

    def test_last_variant_is_default_via_u(self, op):
        """Verify that the unconditional fallback delegates to the U gate with correct phi
        and lambda expressions."""
        default = op.variants[4]
        assert default.when is None
        (step,) = default.operation_steps
        assert step.operation_id == "u3"
        args = dict(step.arguments)
        assert set(args) == {"theta", "phi", "lambda"}
        assert isinstance(args["phi"], OperationUnaryExprData) and args["phi"].op == "neg"
        assert (
            isinstance(args["lambda"], OperationBinaryExprData)
            and args["lambda"].op == "div"
        )

    @pytest.mark.parametrize("variant_idx, expected_op", [(0, "sx"), (2, "x")])
    def test_positive_variants_call_the_gate(self, op, variant_idx, expected_op):
        """Rx(π/2) is SX and rx(π) is X."""
        (step,) = op.variants[variant_idx].operation_steps
        assert isinstance(step, OperationReferenceStepData)
        assert step.operation_id == expected_op

    @pytest.mark.parametrize("variant_idx, expected_core_op", [(1, "sx"), (3, "x")])
    def test_negative_variants_are_z_wrapped(self, op, variant_idx, expected_core_op):
        """Θ < 0 uses rz(−π) → SX or X → rz(π), matching builder z-transform behavior."""
        z_pre, x_step, z_post = op.variants[variant_idx].operation_steps
        assert isinstance(z_pre, OperationReferenceStepData) and z_pre.operation_id == "rz"
        assert (
            isinstance(x_step, OperationReferenceStepData)
            and x_step.operation_id == expected_core_op
        )
        assert (
            isinstance(z_post, OperationReferenceStepData) and z_post.operation_id == "rz"
        )
        assert isinstance(z_pre.arguments[0][1], OperationUnaryExprData)
        assert z_pre.arguments[0][1].op == "neg"
        assert isinstance(z_post.arguments[0][1], OperationNamedConstantData)
        assert z_post.arguments[0][1].name == "pi"


# ── Ry gate ───────────────────────────────────────────────────────────────────


class TestRyGate:
    @pytest.fixture(scope="class")
    def op(self):
        return make_ry_gate()

    def test_has_optional_theta_defaulting_to_pi(self, op):
        """Verify that ry has a single optional theta parameter whose default value is π."""
        p = op.parameters[0]
        assert p.name == "theta"
        assert p.optional is True
        assert isinstance(p.default_value, OperationNamedConstantData)
        assert p.default_value.name == "pi"

    def test_has_five_variants(self, op):
        """Ry has its ±π/2 and ±π variants and the U fallback, whatever X(π) plays."""
        assert len(op.variants) == 5

    def test_pi_over_2_variant_has_z_wrap(self, op):
        """Θ ≈ π/2: rz(−π/2) → SX → rz(π/2)."""
        variant = op.variants[0]
        assert isinstance(variant.when, OperationComparisonPredicateData)
        assert variant.when.op == "isclose"
        z_pre, x, z_post = variant.operation_steps
        assert isinstance(z_pre, OperationReferenceStepData) and z_pre.operation_id == "rz"
        assert isinstance(x, OperationReferenceStepData) and x.operation_id == "sx"
        assert (
            isinstance(z_post, OperationReferenceStepData) and z_post.operation_id == "rz"
        )
        assert isinstance(z_pre.arguments[0][1], OperationUnaryExprData)
        assert z_pre.arguments[0][1].op == "neg"
        assert isinstance(z_post.arguments[0][1], OperationBinaryExprData)
        assert z_post.arguments[0][1].op == "div"

    def test_pi_variants_wrap_x_and_test_the_angle_only(self, op):
        """Θ ≈ ±π: rz(∓π/2) → X → rz(±π/2)."""
        for variant in op.variants[2:4]:
            assert isinstance(variant.when, OperationComparisonPredicateData)
            assert [s.operation_id for s in variant.operation_steps] == ["rz", "x", "rz"]

    @pytest.mark.parametrize(
        "index, pre_z, post_z",
        [(2, _NEG_PI_OVER_2, _PI_OVER_2), (3, _PI_OVER_2, _NEG_PI_OVER_2)],
        ids=["pi", "neg_pi"],
    )
    def test_pi_variants_wrap_x_in_z(self, op, index, pre_z, post_z):
        """For θ ≈ π, ry is rz(−π/2) → X → rz(π/2); for θ ≈ −π, the mirror image."""
        z_pre, _, z_post = op.variants[index].operation_steps
        assert dict(z_pre.arguments) == {"theta": pre_z}
        assert dict(z_post.arguments) == {"theta": post_z}

    def test_default_variant_delegates_to_u_with_zero_phi_lambda(self, op):
        """Verify that the ry fallback U variant uses phi=0 and lambda=0."""
        default = op.variants[4]
        assert default.when is None
        (step,) = default.operation_steps
        assert step.operation_id == "u3"
        args = dict(step.arguments)
        assert args["phi"] == 0.0
        assert args["lambda"] == 0.0


# ── U gate ────────────────────────────────────────────────────────────────────


class TestUGate:
    @pytest.fixture(scope="class")
    def op(self):
        return make_u_gate()

    def test_has_three_parameters(self, op):
        """Verify that U has exactly three optional parameters: theta, phi, and lambda."""
        names = [p.name for p in op.parameters]
        assert names == ["theta", "phi", "lambda"]
        for p in op.parameters:
            assert p.optional is True
            assert p.default_value is None

    def test_decomposition_steps(self, op):
        """Rz(λ+π) → SX → rz(π−θ) → SX → rz(φ)."""
        z_lamb, x1, z_theta, x2, z_phi = op.variants[0].operation_steps

        assert (
            isinstance(z_lamb, OperationReferenceStepData) and z_lamb.operation_id == "rz"
        )
        assert isinstance(z_lamb.arguments[0][1], OperationBinaryExprData)
        assert z_lamb.arguments[0][1].op == "add"

        assert isinstance(x1, OperationReferenceStepData) and x1.operation_id == "sx"

        assert (
            isinstance(z_theta, OperationReferenceStepData) and z_theta.operation_id == "rz"
        )
        assert isinstance(z_theta.arguments[0][1], OperationBinaryExprData)
        assert z_theta.arguments[0][1].op == "sub"

        assert isinstance(x2, OperationReferenceStepData) and x2.operation_id == "sx"
        assert isinstance(z_phi, OperationReferenceStepData) and z_phi.operation_id == "rz"


# ── Hadamard, measure, initiate ───────────────────────────────────────────────


class TestHadamardGate:
    @pytest.fixture(scope="class")
    def op(self):
        return make_had_operation()

    def test_decomposes_as_z_then_ry_pi_over_2(self, op):
        """Verify that H decomposes as Z → ry(π/2), matching the builder had()
        implementation."""
        z_step, y_step = op.variants[0].operation_steps
        assert isinstance(z_step, OperationReferenceStepData) and z_step.operation_id == "z"
        assert (
            isinstance(y_step, OperationReferenceStepData) and y_step.operation_id == "ry"
        )
        theta_val = y_step.arguments[0][1]
        assert isinstance(theta_val, OperationBinaryExprData) and theta_val.op == "div"
        assert isinstance(theta_val.left, OperationNamedConstantData)
        assert theta_val.right == 2


class TestMeasureOperation:
    @pytest.fixture(scope="class")
    def op(self):
        return make_measure_operation("q0")

    def test_fires_pulse_then_acquire(self, op):
        """Verify that measure emits a pulse on the measure mode followed by an acquire
        step."""
        pulse, acquire = _gate_body(op.variants[0])
        assert isinstance(pulse, PulseOperationStepData)
        assert pulse.mode_id == "readout_measure"
        assert pulse.waveform_definition == "measure"
        assert isinstance(acquire, AcquireOperationStepData)
        assert acquire.mode_id == "readout_acquire"
        assert acquire.acquire_definition == "acquire"


class TestInitiateOperation:
    @pytest.fixture(scope="class")
    def op(self):
        return make_initiate_operation("q0")

    def test_is_no_op(self, op):
        """Verify that initiate is a native gate with one unconditional variant that only
        syncs the qubit."""
        assert op.kind == "native"
        assert len(op.variants) == 1
        assert _gate_body(op.variants[0]) == ()


class TestResetOperation:
    @pytest.fixture(scope="class")
    def passive_op(self):
        return make_passive_reset_operation(duration_ps=1_000_000_000)

    @pytest.fixture(scope="class")
    def ddrop_op(self):
        return make_ddrop_reset_operation()

    @pytest.fixture(scope="class")
    def ddrop_op_with_delay(self):
        return make_ddrop_reset_operation(delay_ps=50_000)

    @pytest.fixture(scope="class")
    def reset_op(self):
        return make_reset_operation("q0")

    def test_passive_reset_uses_drive_delay(self, passive_op):
        """Verify passive reset is represented as a delay on drive mode."""
        (step,) = passive_op.variants[0].operation_steps
        assert isinstance(step, DelayOperationStepData)
        assert step.mode_id == "drive"

    def test_ddrop_reset_uses_reset_pulse(self, ddrop_op):
        """Verify DDROP reset without delay emits only the two pulse steps."""
        qubit_pulse, res_pulse = ddrop_op.variants[0].operation_steps
        assert isinstance(qubit_pulse, PulseOperationStepData)
        assert qubit_pulse.mode_id == "reset"
        assert qubit_pulse.waveform_definition == "ddrop_reset"
        assert isinstance(res_pulse, PulseOperationStepData)
        assert res_pulse.mode_id == "readout_reset"
        assert res_pulse.waveform_definition == "ddrop_reset"

    def test_ddrop_reset_with_delay_appends_delay_steps(self, ddrop_op_with_delay):
        """Verify DDROP reset with delay_ps appends integer delay steps on each mode."""
        qubit_pulse, res_pulse, qubit_delay, res_delay = ddrop_op_with_delay.variants[
            0
        ].operation_steps

        assert isinstance(qubit_pulse, PulseOperationStepData)
        assert qubit_pulse.mode_id == "reset"
        assert isinstance(res_pulse, PulseOperationStepData)
        assert res_pulse.mode_id == "readout_reset"

        assert isinstance(qubit_delay, DelayOperationStepData)
        assert qubit_delay.mode_id == "reset"
        assert qubit_delay.duration == 50_000

        assert isinstance(res_delay, DelayOperationStepData)
        assert res_delay.mode_id == "readout_reset"
        assert res_delay.duration == 50_000

    def test_reset_defaults_to_passive_when_no_metadata(self, reset_op):
        """Verify reset defaults to passive reset when no reset metadata is supplied."""
        assert len(reset_op.variants) == 1
        (step,) = _gate_body(reset_op.variants[0])
        assert isinstance(step, OperationReferenceStepData)
        assert step.operation_id == "passive_reset"
        assert reset_op.parameters == ()

    def test_reset_uses_default_reset_method_operation_name(self):
        """Verify reset resolves the default method via operation_name metadata."""
        reset_methods = (
            ResetData(
                type="passive",
                operation_name="passive_custom",
                attributes=(AttributeEntry(key="duration", value=1234),),
            ),
            ResetData(
                type="ddrop",
                operation_name="ddrop_custom",
                attributes=(),
            ),
        )

        op = make_reset_operation(
            "q0",
            reset_methods=reset_methods,
            default_reset_method="ddrop",
        )

        assert op.parameters == ()
        assert len(op.variants) == 1
        (step,) = _gate_body(op.variants[0])
        assert isinstance(step, OperationReferenceStepData)
        assert step.operation_id == "ddrop_custom"

    def test_reset_passive_uses_operation_name_from_reset_metadata(self):
        """Verify passive reset forwards to the operation named in reset metadata."""
        reset_methods = (
            ResetData(
                type="passive",
                operation_name="passive_custom",
                attributes=(AttributeEntry(key="duration", value=4321),),
            ),
        )

        op = make_reset_operation(
            "q0",
            reset_methods=reset_methods,
            default_reset_method="passive",
        )

        assert op.parameters == ()
        (step,) = _gate_body(op.variants[0])
        assert isinstance(step, OperationReferenceStepData)
        assert step.operation_id == "passive_custom"


# ── ZX / ECR / CNOT / cancellations ──────────────────────────────────────────


class TestZxOperation:
    @pytest.fixture(scope="class")
    def op(self):
        return make_zx_operation(target_qubit_id="q1", own_qubit_id="q0")

    def test_properties(self, op):
        """Verify that the ZX operation has the expected id, kind, and interface."""
        assert op.id == "zx_q1"
        assert op.kind == "primitive"
        assert op.interface == "private"

    def test_pi_4_variant_plays_the_target_tones(self, op):
        """Verify the π/4 variant: sync → the tones on the target → sync, the syncs covering
        both qubits' drive and both tones."""
        sync_pre, tones, sync_post = op.variants[0].operation_steps
        assert isinstance(sync_pre, SyncOperationStepData)
        assert sync_pre.mode_refs == frozenset(
            {
                OperationModeReferenceData(mode_id="drive"),
                OperationModeReferenceData(mode_id="drive", qubit_id="q1"),
                OperationModeReferenceData(mode_id="q0.cross_resonance", qubit_id="q1"),
                OperationModeReferenceData(
                    mode_id="q0.cross_resonance_cancellation", qubit_id="q1"
                ),
            }
        )
        assert tones == OperationReferenceStepData(
            operation_id="zx_pi_4_tones_q0", qubit_id="q1"
        )
        assert sync_post == sync_pre

    def test_neg_pi_4_variant_is_pi_4_between_pi_shifts(self, op):
        """Verify the −π/4 variant plays the π/4 steps with a π phase shift on both of the
        target's tone modes before and after, so the tones are inverted and the frames end
        where they started."""
        shifts = tuple(
            PhaseShiftOperationStepData(
                mode_ref=OperationModeReferenceData(mode_id=mode_id, qubit_id="q1"),
                phase=OperationNamedConstantData(name="pi"),
            )
            for mode_id in ("q0.cross_resonance", "q0.cross_resonance_cancellation")
        )
        assert op.variants[1].operation_steps == (
            *shifts,
            *op.variants[0].operation_steps,
            *shifts,
        )

    def test_fallback_variant_is_error(self, op):
        """Verify that the unconditional fallback contains an ErrorOperationStepData
        signalling NotImplementedError."""
        fallback = op.variants[2]
        assert fallback.when is None
        (step,) = fallback.operation_steps
        assert isinstance(step, ErrorOperationStepData)
        assert step.error_type == "NotImplementedError"


class TestZxTonesOperation:
    def test_tones_play_on_the_target_modes(self):
        """The target owns the tones: the zx_pi_4 waveform on its CR and CRC modes for the
        control."""
        op = make_zx_pi_4_tones_operation(control_qubit_id="q0")
        assert (op.id, op.kind, op.interface) == (
            "zx_pi_4_tones_q0",
            "primitive",
            "private",
        )
        (variant,) = op.variants
        assert variant.operation_steps == (
            PulseOperationStepData(
                mode_id="q0.cross_resonance", waveform_definition="zx_pi_4"
            ),
            PulseOperationStepData(
                mode_id="q0.cross_resonance_cancellation", waveform_definition="zx_pi_4"
            ),
        )


class TestEcrOperation:
    @pytest.fixture(scope="class")
    def op(self):
        return make_ecr_operation(target_qubit_id="q1", own_qubit_id="q0")

    def test_plays_x_pi_between_the_zx_calls(self, op):
        """ECR is native: ZX(π/4), one ``x_pi`` where the control plays it, ZX(−π/4)."""
        assert op.id == "ecr_q1"
        assert op.interface == "private"
        (variant,) = op.variants
        assert variant.when is None
        zx_fwd, x, zx_rev = _gate_body(variant, "q0", "q1")
        assert (
            isinstance(zx_fwd, OperationReferenceStepData)
            and zx_fwd.operation_id == "zx_q1"
        )
        assert dict(zx_fwd.arguments)["theta"].op == "div"  # π/4 = π÷4
        assert isinstance(x, OperationReferenceStepData) and x.operation_id == "x_pi"
        assert (
            isinstance(zx_rev, OperationReferenceStepData)
            and zx_rev.operation_id == "zx_q1"
        )
        assert dict(zx_rev.arguments)["theta"].op == "neg"  # −π/4

    def test_without_x_pi_plays_two_x_pi_2(self):
        (variant,) = make_ecr_operation(
            target_qubit_id="q1", own_qubit_id="q0", has_x_pi=False
        ).variants
        assert variant.when is None
        assert [s.operation_id for s in _gate_body(variant, "q0", "q1")] == [
            *("zx_q1", "x_pi_2", "x_pi_2", "zx_q1")
        ]


class TestCnotOperation:
    @pytest.fixture(scope="class")
    def op(self):
        return make_cnot_operation(target_qubit_id="q1")

    def test_decomposes_via_ecr(self, op):
        """Verify that CNOT decomposes as ECR → X(ctrl) → rz(ctrl, −π/2) → rx(tgt, −π/2)."""
        assert op.id == "cnot_q1"
        assert op.interface == "public"
        ecr, x_ctrl, z_ctrl, x_tgt = op.variants[0].operation_steps
        assert isinstance(ecr, OperationReferenceStepData) and ecr.operation_id == "ecr_q1"
        assert isinstance(x_ctrl, OperationReferenceStepData) and x_ctrl.operation_id == "x"
        assert (
            isinstance(z_ctrl, OperationReferenceStepData) and z_ctrl.operation_id == "rz"
        )
        assert isinstance(x_tgt, OperationReferenceStepData)
        assert x_tgt.operation_id == "rx"
        assert x_tgt.qubit_id == "q1"


# ── DefaultOperationBuilder class ────────────────────────────────────────────


def test_make_cz_operation_references_h_and_cnot():
    op = make_cz_operation("q1")

    assert (op.id, op.kind, op.interface, op.parameters) == ("cz_q1", "gate", "public", ())
    assert len(op.variants) == 1
    (variant,) = op.variants
    assert variant.when is None
    assert variant.operation_steps == (
        OperationReferenceStepData(operation_id="h", qubit_id="q1"),
        OperationReferenceStepData(operation_id="cnot_q1"),
        OperationReferenceStepData(operation_id="h", qubit_id="q1"),
    )


class TestDefaultOperationBuilder:
    @pytest.fixture(scope="class")
    def builder(self):
        return DefaultOperationBuilder(qubit_id="q0")

    @pytest.fixture(scope="class")
    def builder_coupled(self):
        return DefaultOperationBuilder(
            qubit_id="q0", coupled_qubit_ids=("q1",), control_qubit_ids=("q2",)
        )

    @pytest.fixture(scope="class")
    def builder_no_x_pi(self):
        return DefaultOperationBuilder(qubit_id="q0", has_x_pi=False)

    @pytest.fixture(scope="class")
    def single_qubit_ops(self, builder):
        return builder.build_single_qubit_operations()

    @pytest.fixture(scope="class")
    def full_ops(self, builder_coupled):
        return builder_coupled.build()

    def test_stores_topology_params(self):
        """Verify that the constructor stores qubit_id, coupled_qubit_ids,
        control_qubit_ids, and has_x_pi."""
        b = DefaultOperationBuilder(
            qubit_id="q0",
            coupled_qubit_ids=("q1",),
            control_qubit_ids=("q2",),
            has_x_pi=False,
        )
        assert b.qubit_id == "q0"
        assert b.coupled_qubit_ids == ("q1",)
        assert b.control_qubit_ids == ("q2",)
        assert b.has_x_pi is False

    def test_build_single_qubit_ids(self, single_qubit_ops):
        """Verify that build_single_qubit_operations() returns the expected operation
        IDs."""
        assert {op.id for op in single_qubit_ops} == _SINGLE_QUBIT_ALL_IDS

    def test_build_with_topology_ids_match_module_level(self, full_ops):
        """Verify that build() with full topology returns the same IDs as
        make_default_operations."""
        expected = {
            op.id
            for op in make_default_operations(
                qubit_id="q0", coupled_qubit_ids=("q1",), control_qubit_ids=("q2",)
            )
        }
        assert {op.id for op in full_ops} == expected

    def test_make_rz_gate_passes_controls(self):
        """Verify that make_rz_gate() shifts the CR and CRC modes of each control."""
        builder = DefaultOperationBuilder(qubit_id="q0", control_qubit_ids=("q1",))
        op = builder.make_rz_gate()
        assert len(_gate_body(op.variants[0])) == 3  # drive + CR + CRC

    def test_make_x_propagates_has_x_pi_false(self, builder_no_x_pi):
        """The builder passes has_x_pi=False to make_x_gate: SX twice."""
        assert builder_no_x_pi.make_x_gate() == make_x_gate("q0", has_x_pi=False)

    def test_make_ecr_propagates_has_x_pi_false(self, builder_no_x_pi):
        """The builder passes has_x_pi=False to make_ecr_operation."""
        assert builder_no_x_pi.make_ecr_operation("q1") == make_ecr_operation(
            "q1", "q0", has_x_pi=False
        )

    def test_constructor_requires_qubit_id(self):
        """Verify that qubit_id is a required non-empty string."""
        with pytest.raises(ValueError, match="qubit_id"):
            DefaultOperationBuilder(qubit_id=None)  # type: ignore[arg-type]

    def test_constructor_rejects_empty_qubit_id(self):
        """Verify that an empty qubit_id is rejected."""
        with pytest.raises(ValueError, match="qubit_id"):
            DefaultOperationBuilder(qubit_id="")

    def test_private_single_qubit_operations_include_primitives(self, builder):
        """Verify that default private support ops include pulse and reset helpers."""
        ids = {op.id for op in builder.make_private_single_qubit_operations()}
        assert ids == {"x_pi_2", "x_pi", "passive_reset"}

    def test_private_single_qubit_operations_respect_has_x_pi(self, builder_no_x_pi):
        """Verify has_x_pi=False removes ``x_pi`` while retaining reset support ops."""
        ids = {op.id for op in builder_no_x_pi.make_private_single_qubit_operations()}
        assert ids == {"x_pi_2", "passive_reset"}

    def test_private_single_qubit_operations_follow_reset_method_operation_name(self):
        """Verify private reset helper operation IDs come from reset metadata."""
        builder = DefaultOperationBuilder(
            qubit_id="q0",
            reset_methods=(
                ResetData(
                    type="passive",
                    operation_name="passive_custom",
                    attributes=(AttributeEntry(key="duration", value=2000),),
                ),
                ResetData(
                    type="ddrop",
                    operation_name="ddrop_custom",
                    attributes=(),
                ),
            ),
            default_reset_method="passive",
            ddrop_delay_ps=75_000,
        )
        private_ops = {op.id: op for op in builder.make_private_single_qubit_operations()}
        assert "passive_custom" in private_ops
        assert "ddrop_custom" in private_ops
        # Verify delay is threaded into the ddrop operation's steps.
        ddrop_steps = private_ops["ddrop_custom"].variants[0].operation_steps
        assert len(ddrop_steps) == 4
        delay_durations = {
            s.duration for s in ddrop_steps if isinstance(s, DelayOperationStepData)
        }
        assert delay_durations == {75_000}

    def test_private_single_qubit_operations_raises_on_unknown_reset_type(self):
        """Verify an unsupported reset method type raises ValueError."""
        builder = DefaultOperationBuilder(
            qubit_id="q0",
            reset_methods=(
                ResetData(
                    type="unknown_type",
                    operation_name="unknown_reset",
                    attributes=(),
                ),
            ),
            default_reset_method="unknown_type",
        )
        with pytest.raises(ValueError, match="Unsupported reset method type"):
            builder.make_private_single_qubit_operations()

    def test_make_reset_operation_uses_builder_default_reset_method(self):
        """Verify builder reset operation points at the default reset method operation."""
        builder = DefaultOperationBuilder(
            qubit_id="q0",
            reset_methods=(
                ResetData(
                    type="passive",
                    operation_name="passive_custom",
                    attributes=(AttributeEntry(key="duration", value=9000),),
                ),
                ResetData(
                    type="ddrop",
                    operation_name="ddrop_custom",
                    attributes=(),
                ),
            ),
            default_reset_method="ddrop",
        )
        reset_op = builder.make_reset_operation()
        (step,) = _gate_body(reset_op.variants[0])
        assert isinstance(step, OperationReferenceStepData)
        assert step.operation_id == "ddrop_custom"

    def test_extra_operations_override_default(self, builder):
        """Verify that an extra OperationData with a matching id replaces the default in
        build_single_qubit_operations."""
        custom_h = OperationData(id="h", kind="gate", interface="public")
        ops = builder.build_single_qubit_operations(extra_operations=(custom_h,))
        h_ops = [op for op in ops if op.id == "h"]
        assert len(h_ops) == 1 and h_ops[0] is custom_h

    def test_build_extra_operations_appended(self, builder):
        """Verify that an extra OperationData with a new id is appended by build."""
        custom_op = OperationData(id="my_custom_gate", kind="gate", interface="public")
        ops = builder.build(extra_operations=(custom_op,))
        assert any(op.id == "my_custom_gate" for op in ops)


# ── Aggregate: make_default_operations ───────────────────────────────────────


class TestDefaultOperations:
    @pytest.fixture(scope="class")
    def ops(self):
        return make_default_operations(qubit_id="q0")

    @pytest.fixture(scope="class")
    def ops_coupled(self):
        return make_default_operations(qubit_id="q0", coupled_qubit_ids=("q1",))

    @pytest.fixture(scope="class")
    def ops_as_target(self):
        return make_default_operations(qubit_id="q1", control_qubit_ids=("q0",))

    @pytest.fixture(scope="class")
    def ops_no_x_pi(self):
        return make_default_operations(qubit_id="q0", has_x_pi=False)

    def test_minimal_args_equals_single_qubit_set(self, ops):
        """Verify that calling with a qubit_id returns the single-qubit operation set."""
        assert {op.id for op in ops} == _SINGLE_QUBIT_ALL_IDS

    def test_with_coupling_adds_expected_ids(self, ops_coupled):
        """A coupled qubit gets ZX, ECR, CNOT and CZ operations."""
        assert {op.id for op in ops_coupled} == _SINGLE_QUBIT_ALL_IDS | _coupling_ids("q1")

    def test_coupling_public_private_split(self, ops_coupled):
        """Verify that CNOT is public and ZX/ECR are private when a coupled qubit is
        present."""
        public_ids = {op.id for op in ops_coupled if op.interface == "public"}
        private_ids = {op.id for op in ops_coupled if op.interface == "private"}
        assert "cnot_q1" in public_ids
        assert {"zx_q1", "ecr_q1"} <= private_ids

    def test_z_gate_on_target_includes_cr_and_crc_shifts(self, ops_as_target):
        """Verify that rz on a target shifts its drive and the CR and CRC modes of its
        control, all owned by the target."""
        z_gate = next(op for op in ops_as_target if op.id == "rz")
        mode_refs = [s.mode_ref for s in _gate_body(z_gate.variants[0], "q1")]
        assert mode_refs == [
            OperationModeReferenceData(mode_id="drive"),
            OperationModeReferenceData(mode_id="q0.cross_resonance"),
            OperationModeReferenceData(mode_id="q0.cross_resonance_cancellation"),
        ]

    def test_as_target_adds_zx_tones_and_cz(self, ops_as_target):
        """Each control qubit adds ZX tones and a CZ on the target."""
        assert {op.id for op in ops_as_target} == (
            _SINGLE_QUBIT_ALL_IDS | _target_ids("q0") | {"cz_q0"}
        )

    def test_target_cz_uses_the_control_qubits_cnot(self, ops_as_target):
        cz = next(op for op in ops_as_target if op.id == "cz_q0")

        assert (cz.kind, cz.interface) == ("gate", "public")
        (variant,) = cz.variants
        assert variant.operation_steps == (
            OperationReferenceStepData(operation_id="h"),
            OperationReferenceStepData(operation_id="cnot_q1", qubit_id="q0"),
            OperationReferenceStepData(operation_id="h"),
        )

    @pytest.mark.parametrize("is_control", [False, True])
    def test_builder_can_override_cz_from_either_qubit(self, is_control):
        replacement = OperationData(id="cz_q1", kind="native", interface="public")

        class CustomBuilder(DefaultOperationBuilder):
            def make_cz_operation(self, partner_qubit_id: str) -> OperationData:
                assert partner_qubit_id == "q1"
                return replacement

        builder = CustomBuilder(
            qubit_id="q0",
            coupled_qubit_ids=("q1",) if is_control else (),
            control_qubit_ids=() if is_control else ("q1",),
        )

        assert next(op for op in builder.build() if op.id == "cz_q1") is replacement

    def test_bidirectional_coupling_keeps_only_the_local_cnot_cz(self):
        ops = make_default_operations(
            qubit_id="q0", coupled_qubit_ids=("q1",), control_qubit_ids=("q1",)
        )

        assert [op for op in ops if op.id == "cz_q1"] == [make_cz_operation("q1")]

    def test_zx_tones_are_private(self, ops_as_target):
        """Verify that the target's ZX tones have a private interface."""
        for op in ops_as_target:
            if op.id in _target_ids("q0"):
                assert op.interface == "private"

    def test_multiple_couplings(self):
        """Verify that multiple coupled and control qubit IDs all produce the correct
        combined operation set."""
        ops = make_default_operations(
            qubit_id="q0", coupled_qubit_ids=("q1", "q2"), control_qubit_ids=("q3",)
        )
        expected = (
            _SINGLE_QUBIT_ALL_IDS
            | _coupling_ids("q1")
            | _coupling_ids("q2")
            | _target_ids("q3")
            | {"cz_q3"}
        )
        assert {op.id for op in ops} == expected

    def test_no_duplicates(self):
        """Verify that no operation id appears more than once across the full topology-aware
        set."""
        ops = make_default_operations(
            qubit_id="q0", coupled_qubit_ids=("q1",), control_qubit_ids=("q2",)
        )
        ids = [op.id for op in ops]
        assert len(ids) == len(set(ids))

    def test_qubit_id_is_required(self):
        """Verify that make_default_operations requires qubit_id."""
        with pytest.raises(
            TypeError,
            match=r"missing 1 required positional argument: 'qubit_id'",
        ):
            make_default_operations()  # type: ignore[call-arg]

    def test_without_x_pi_excludes_x_pi(self, ops_no_x_pi):
        """Verify that has_x_pi=False removes ``x_pi`` from the full operation set."""
        assert "x_pi" not in {op.id for op in ops_no_x_pi}

    def test_without_x_pi_no_operation_references_x_pi(self, ops_no_x_pi):
        """With has_x_pi=False, no operation references ``x_pi``, which is not built."""
        referenced = {
            step.operation_id
            for op in ops_no_x_pi
            for variant in op.variants
            for step in variant.operation_steps
            if isinstance(step, OperationReferenceStepData)
        }
        assert "x_pi" not in referenced

    def test_extra_operations_append_new(self):
        """Verify that an extra OperationData with a new id is appended to the full
        topology-aware set."""
        custom_op = OperationData(id="my_custom_gate", kind="gate", interface="public")
        ops = make_default_operations(qubit_id="q0", extra_operations=(custom_op,))
        assert any(op.id == "my_custom_gate" for op in ops)

    def test_all_default_parameters_use_valid_type_exprs(self):
        """Verify that every OperationParameterData in the full default set uses a type_expr
        that is a valid Python type-annotation expression.

        Delegates to :func:`type_expr_checker.is_valid_type_expr` which accepts names,
        subscripts, ``|`` unions, and tuple slices while rejecting literals, arithmetic,
        and call expressions.
        """
        from tests.unit.experimental.system_data.materialisers.operations import (
            type_expr_checker,
        )

        ops = make_default_operations(
            qubit_id="q0", coupled_qubit_ids=("q1",), control_qubit_ids=("q2",)
        )
        invalid = [
            (op.id, p.name, p.type_expr)
            for op in ops
            for p in op.parameters
            if not type_expr_checker.is_valid_type_expr(p.type_expr)
        ]
        assert invalid == [], f"Parameters with invalid type_expr: {invalid}"


# ── Levels ────────────────────────────────────────────────────────────────────

_PRIMITIVE_IDS = frozenset(
    {
        "x_pi_2",
        "x_pi",
        "passive_reset",
        "ddrop_reset",
        "zx_q1",
        *_target_ids("q1"),
    }
)


def _make_coupled_q0_operations_with_resets() -> tuple[OperationData, ...]:
    """Operations for q0, coupled both ways with q1, with passive and DDROP reset."""
    reset_methods = (
        ResetData(
            type="passive",
            operation_name="passive_reset",
            attributes=(AttributeEntry(key="duration", value=1000),),
        ),
        ResetData(type="ddrop", operation_name="ddrop_reset"),
    )
    return make_default_operations(
        qubit_id="q0",
        coupled_qubit_ids=("q1",),
        control_qubit_ids=("q1",),
        reset_methods=reset_methods,
    )


_NATIVE_IDS = frozenset(
    {"sx", "x", "ecr_q1", "rz", "measure", "reset", "delay", "id", "initiate"}
)


def test_kind_of_each_default_operation():
    """The primitives are the X(π) pulses, ZX, the ZX tones and the reset methods; the
    native gates are SX, X, ECR, rz, measure, reset, delay, id and initiate; every other
    operation is a gate, and none is composite."""
    operations = _make_coupled_q0_operations_with_resets()
    kinds = {op.id: op.kind for op in operations}
    assert {i for i, k in kinds.items() if k == "primitive"} == _PRIMITIVE_IDS
    assert {i for i, k in kinds.items() if k == "native"} == _NATIVE_IDS
    assert set(kinds.values()) == {"gate", "native", "primitive"}


def test_default_operation_bodies_follow_their_kind():
    """Native plays pulses or calls primitives, a gate calls only gates, and a primitive
    calls only primitives."""
    by_qubit = {
        "q0": _make_coupled_q0_operations_with_resets(),
        "q1": make_default_operations(
            qubit_id="q1", coupled_qubit_ids=("q0",), control_qubit_ids=("q0",)
        ),
    }
    kinds = {(q, op.id): op.kind for q, ops in by_qubit.items() for op in ops}

    for qubit, operations in by_qubit.items():
        for operation in operations:
            called = {
                kinds[(step.qubit_id or qubit, step.operation_id)]
                for variant in operation.variants
                for step in variant.operation_steps
                if isinstance(step, OperationReferenceStepData)
            }
            allowed = {"gate": {"gate", "native"}}.get(operation.kind, {"primitive"})
            assert called <= allowed, (qubit, operation.id)


@pytest.mark.parametrize("has_x_pi", [True, False])
def test_native_variants_start_and_end_with_a_qubit_sync(has_x_pi):
    """Every variant of every native gate syncs all its qubits first and last: the owner,
    and the target for ``ecr_<t>``. Without a calibrated X(π), X is a gate, not native."""
    operations = make_default_operations(
        "q0", coupled_qubit_ids=("q1",), control_qubit_ids=("q2",), has_x_pi=has_x_pi
    )
    natives = [op for op in operations if op.kind == "native"]
    assert {op.id for op in natives} == (_NATIVE_IDS if has_x_pi else _NATIVE_IDS - {"x"})
    for op in natives:
        gate_qubits = ("q0", "q1") if op.id == "ecr_q1" else ("q0",)
        for variant in op.variants:
            _gate_body(variant, *gate_qubits)


def test_only_native_gates_have_qubit_syncs():
    operations = make_default_operations(
        "q0", coupled_qubit_ids=("q1",), control_qubit_ids=("q2",)
    )
    for op in operations:
        if op.kind == "native":
            continue
        for variant in op.variants:
            assert not any(
                isinstance(step, QubitSyncOperationStepData)
                for step in variant.operation_steps
            ), op.id


def test_only_zx_has_an_error_variant():
    """Pin where the defaults use an error step: only ZX, for an angle other than ±π/4.

    No native gate is an error in disguise.
    """
    operations = make_default_operations(
        qubit_id="q0", coupled_qubit_ids=("q1",), control_qubit_ids=("q1",)
    )
    with_error = {
        op.id
        for op in operations
        for variant in op.variants
        if any(isinstance(s, ErrorOperationStepData) for s in variant.operation_steps)
    }
    assert with_error == {"zx_q1"}


def _mode_refs(operation: OperationData, owner: str):
    """Yield ``(qubit_id, mode_id)`` for every mode any variant of ``operation`` uses."""
    for variant in operation.variants:
        for step in variant.operation_steps:
            match step:
                case OperationData():
                    yield from _mode_refs(step, owner)
                case PulseOperationStepData() | AcquireOperationStepData():
                    yield owner, step.mode_id
                case DelayOperationStepData():
                    yield owner, step.mode_id
                case SyncOperationStepData():
                    for ref in step.mode_refs:
                        yield ref.qubit_id or owner, ref.mode_id
                case PhaseShiftOperationStepData() | PhaseSetOperationStepData():
                    yield step.mode_ref.qubit_id or owner, step.mode_ref.mode_id


def test_default_operations_use_modes_the_purr_materialiser_builds():
    """Every mode a default operation uses exists on the qubit it names, on materialised
    echo qubits."""
    model = EchoModelLoader(qubit_count=2).load()
    data = materialise(source_payload=json.loads(model.get_calibration()))
    modes = {(qubit.id, mode.id) for qubit in data.qubits for mode in qubit.modes}
    missing = {
        (qubit.id, operation.id, ref)
        for qubit in data.qubits
        for operation in qubit.operations
        for ref in _mode_refs(operation, qubit.id)
        if ref not in modes
    }
    assert missing == set()


def _operation_refs(operation: OperationData, owner: str):
    """Yield ``(qubit_id, operation_id)`` for every operation any variant of ``operation``
    references."""
    for variant in operation.variants:
        for step in variant.operation_steps:
            match step:
                case OperationData():
                    yield from _operation_refs(step, owner)
                case OperationReferenceStepData():
                    yield step.qubit_id or owner, step.operation_id


def _materialise_echo(direct_x_pi: bool):
    """Materialise a two-qubit echo model, each qubit playing X(π) directly or not."""
    model = EchoModelLoader(qubit_count=2).load()
    for qubit in model.qubits:
        qubit.direct_x_pi = direct_x_pi
    return materialise(source_payload=json.loads(model.get_calibration()))


@pytest.mark.parametrize("direct_x_pi", [False, True], ids=["x_pi_2", "x_pi"])
def test_default_operations_reference_operations_that_exist(direct_x_pi):
    """Every operation a default operation references exists on the qubit it names, on
    materialised echo qubits, including the ZX tones the control plays on the target."""
    data = _materialise_echo(direct_x_pi)
    operations = {(qubit.id, op.id) for qubit in data.qubits for op in qubit.operations}
    references = {
        (qubit.id, operation.id, ref)
        for qubit in data.qubits
        for operation in qubit.operations
        for ref in _operation_refs(operation, qubit.id)
    }
    assert ("Q0", "zx_Q1", ("Q1", "zx_pi_4_tones_Q0")) in references
    assert {r for r in references if r[2] not in operations} == set()


_OLD_IDS = {"X", "Y", "Z", "H", "U", "SX", "SXdg", "S", "Sdg", "T", "Tdg", "X_pi", "X_pi_2"}


def _assert_ids_are_lower_case(ids: set[str], qubit_ids: set[str]) -> None:
    """Every id is lower case apart from its qubit suffix, with ``u3`` and no ``cx``."""
    names = {split_operation_id(op_id, qubit_ids).name for op_id in ids}
    assert {name for name in names if name != name.lower()} == set()
    assert "u3" in names
    assert "cx" not in names


@pytest.mark.parametrize("has_x_pi", [False, True])
def test_default_operation_ids_are_lower_case(has_x_pi):
    """The ids were renamed to lower case; ``U`` is ``u3`` and ``cx_<t>`` is gone."""
    operations = make_default_operations(
        qubit_id="q0",
        coupled_qubit_ids=("q1",),
        control_qubit_ids=("q1",),
        has_x_pi=has_x_pi,
    )
    ids = {op.id for op in operations}
    _assert_ids_are_lower_case(ids, {"q0", "q1"})
    assert ("x_pi" in ids) is has_x_pi
    assert ids.isdisjoint(_OLD_IDS)


@pytest.mark.parametrize("direct_x_pi", [False, True], ids=["x_pi_2", "x_pi"])
def test_echo_operation_ids_are_lower_case(direct_x_pi):
    """The same holds on materialised echo qubits, the ids they reference included."""
    data = _materialise_echo(direct_x_pi)
    qubit_ids = {qubit.id for qubit in data.qubits}
    ids = {op.id for qubit in data.qubits for op in qubit.operations}
    references = {
        ref[1]
        for qubit in data.qubits
        for operation in qubit.operations
        for ref in _operation_refs(operation, qubit.id)
    }
    _assert_ids_are_lower_case(ids | references, qubit_ids)
    assert ("x_pi" in ids) is direct_x_pi


# ── Device overrides ──────────────────────────────────────────────────────────


def _reference_cycle(operations: tuple[OperationData, ...]) -> list[str] | None:
    """Return a cycle of same-qubit references, as operation ids, or ``None``."""
    calls = {
        op.id: {
            step.operation_id
            for variant in op.variants
            for step in variant.operation_steps
            if isinstance(step, OperationReferenceStepData) and step.qubit_id is None
        }
        for op in operations
    }
    path: list[str] = []
    done: set[str] = set()

    def visit(op_id: str) -> list[str] | None:
        if op_id in path:
            return [*path[path.index(op_id) :], op_id]
        if op_id in done or op_id not in calls:
            return None
        path.append(op_id)
        for callee in sorted(calls[op_id]):
            if cycle := visit(callee):
                return cycle
        path.pop()
        done.add(op_id)
        return None

    return next((c for op_id in calls if (c := visit(op_id))), None)


def _native_rotation(op_id: str) -> OperationData:
    """A native rotation that plays one pulse, standing in for a device's own pulses."""
    return OperationData(
        id=op_id,
        kind="native",
        interface="public",
        parameters=(OperationParameterData(name="theta", type_expr="float"),),
        variants=(
            OperationVariantData(
                operation_steps=(
                    PulseOperationStepData(mode_id="drive", waveform_definition="x_pi_2"),
                )
            ),
        ),
    )


def _rx_alias(op_id: str, theta) -> OperationData:
    return OperationData(
        id=op_id,
        kind="gate",
        interface="public",
        variants=(
            OperationVariantData(
                operation_steps=(
                    OperationReferenceStepData(
                        operation_id="rx", arguments=(("theta", theta),)
                    ),
                )
            ),
        ),
    )


class _NativeRotationBuilder(DefaultOperationBuilder):
    """The supported override for a device whose rotations are native: rx, ry, X and SX
    move together."""

    def make_rx_gate(self) -> OperationData:
        return _native_rotation("rx")

    def make_ry_gate(self) -> OperationData:
        return _native_rotation("ry")

    def make_x_gate(self) -> OperationData:
        return _rx_alias("x", OperationNamedConstantData(name="pi"))

    def make_sx_operation(self) -> OperationData:
        return _rx_alias(
            "sx",
            OperationBinaryExprData(
                op="div", left=OperationNamedConstantData(name="pi"), right=2
            ),
        )


class _OnlyXOverriddenBuilder(DefaultOperationBuilder):
    """An override that moved only X to rx(π), as worked before rx called X."""

    def make_x_gate(self) -> OperationData:
        return _rx_alias("x", OperationNamedConstantData(name="pi"))


def test_native_rotation_override_has_no_cycle():
    """Overriding rx, ry, X and SX together gives no reference cycle, and every reference is
    defined."""
    operations = _NativeRotationBuilder(qubit_id="q0", has_x_pi=False).build()
    assert _reference_cycle(operations) is None
    kinds = {op.id: op.kind for op in operations}
    assert (kinds["rx"], kinds["ry"]) == ("native", "native")
    assert (kinds["x"], kinds["sx"]) == ("gate", "gate")
    ids = {op.id for op in operations}
    referenced = {
        step.operation_id
        for op in operations
        for variant in op.variants
        for step in variant.operation_steps
        if isinstance(step, OperationReferenceStepData)
    }
    assert referenced <= ids


def test_overriding_only_x_as_rx_makes_a_cycle():
    """The default rx calls X at ±π, so X must not call rx unless rx is overridden too."""
    operations = _OnlyXOverriddenBuilder(qubit_id="q0").build()
    cycle = _reference_cycle(operations)
    assert cycle[0] == cycle[-1]
    assert set(cycle) == {"x", "rx"}


def test_two_x_pi_2_match_the_legacy_x_pi_up_to_global_phase():
    """Without a direct X(π), QuantumInstructionBuilder plays rz(3π/2), X(π/2), X(π/2),
    rz(−π/2).

    The default ``x`` and ``ecr`` play only the two ``x_pi_2``; the rotation is the same.
    """

    def rx(theta):
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        return np.array([[c, -1j * s], [-1j * s, c]])

    def rz(theta):
        return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])

    legacy = rz(-np.pi / 2) @ rx(np.pi / 2) @ rx(np.pi / 2) @ rz(3 * np.pi / 2)
    default = rx(np.pi / 2) @ rx(np.pi / 2)
    phase = legacy[0, 1] / default[0, 1]
    assert np.isclose(abs(phase), 1)
    assert np.allclose(legacy, phase * default)
