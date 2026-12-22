# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Default operation construction functions for standard superconducting-qubit gate sets.

This module provides functions that construct canonical
:class:`~qat.experimental.system_data.canonical.schema.OperationData` instances for
the standard single-qubit gate set (``x_pi_2``, ``x_pi``, ``z``, ``x``, ``u3``, ``measure``)
and multi-qubit gates (``cnot`` via ``ecr`` and ``cz`` via ``cnot``).

Both qubits in a coupling expose ``cz_<partner>``, which calls CNOT on its control qubit.

Gate and X(π) primitive ids are lower case, apart from a qubit suffix. They were renamed
in 2026, a breaking change: ``X``, ``Y``, ``Z``, ``H``, ``U``, ``SX``, ``SXdg``, ``S``,
``Sdg``, ``T``, ``Tdg``, ``X_pi`` and ``X_pi_2`` became ``x``, ``y``, ``z``, ``h``, ``u3``,
``sx``, ``sxdg``, ``s``, ``sdg``, ``t``, ``tdg``, ``x_pi`` and ``x_pi_2``, and the
``cx_<target>`` placeholder was removed: ``cnot_<target>`` is the CNOT.

These factories are designed for use by materialiser plugins such as the PuRR
materialiser, but are not tied to any specific source format.

Levels
------

Each default operation has a ``kind`` of ``"native"``, ``"gate"`` or ``"primitive"``;
none is ``"composite"``.

- **native:** ``sx``, ``ecr_<t>``, ``rz``, ``measure``, ``reset``, ``delay``, ``id``
  and ``initiate``, and ``x`` when the qubit plays X(π) as one ``x_pi``. They play
  pulses or call primitives only, and each starts and ends with a qubit sync on all
  its qubits: the owner, and the target for ``ecr_<t>``.
- **primitive:** ``x_pi_2``, ``x_pi``, ``zx_<t>`` on the control, the tones it plays
  (``zx_pi_4_tones_<control>``, on the target) and the reset methods.
- **gate:** every other operation, ``rx``, ``ry`` and ``u3`` included, and ``x`` as
  ``sx`` twice when the qubit does not play X(π) as one ``x_pi``. They call gates only, so
  they decompose into the native gates.

Overriding
----------

An override of a native gate should keep its qubit syncs: materialisation warns when it
does not.

``rx`` and ``ry`` decompose into ``sx`` and ``x``. So a device whose ``rx`` and ``ry``
are native, with ``x`` and ``sx`` as ``rx(π)`` and ``rx(π/2)``, must override ``rx``,
``ry``, ``x`` and ``sx`` together, each with its new kind. Overriding ``x`` alone as
``rx(π)`` makes a cycle, ``x → rx → x``.

Mode IDs
--------

The following mode IDs are assumed to exist on the target qubit:

- ``drive`` — main qubit drive channel, used for X pulses and virtual Z frame shifts.
- ``readout_measure`` — measurement pulse channel.
- ``readout_acquire`` — signal acquisition channel.

When constructing topology-aware two-qubit operations, the following coupling mode IDs
are also expected. They are at the target's frequency, so the target owns both, while
the control owns the ZX, ECR and CNOT operations that use them:

- ``<control>.cross_resonance`` — the control's cross-resonance drive, at the target's
    frequency.
- ``<control>.cross_resonance_cancellation`` — the cancellation tone.

Waveform and acquire-definition IDs
------------------------------------

The following identifiers are assumed to match waveform and acquire definitions present
in the mode's calibration data, as built by the PuRR qubit materialiser:

- ``x_pi_2`` — half-pi X pulse.
- ``x_pi`` — full-pi X pulse.
- ``zx_pi_4`` — ZX(π/4) cross-resonance pulse.
- ``measure`` — measurement pulse.
- ``acquire`` — acquisition definition.
"""

from typing import Any, Literal

from qat.experimental.system_data.canonical.attributes import get_attribute_value
from qat.experimental.system_data.canonical.schema import (
    AcquireOperationStepData,
    AttributeEntry,
    DelayOperationStepData,
    ErrorOperationStepData,
    OperationBinaryExprData,
    OperationComparisonPredicateData,
    OperationData,
    OperationKind,
    OperationModeReferenceData,
    OperationNamedConstantData,
    OperationParameterData,
    OperationParameterRefData,
    OperationReferenceStepData,
    OperationUnaryExprData,
    OperationVariantData,
    PhaseShiftOperationStepData,
    PulseOperationStepData,
    QubitSyncOperationStepData,
    ResetData,
    SyncOperationStepData,
)
from qat.experimental.system_data.materialisers.operations.operation_builder import (
    AbstractOperationBuilder,
)

# ── Shared symbolic values ────────────────────────────────────────────────────

_PI = OperationNamedConstantData(name="pi")

_PI_OVER_2 = OperationBinaryExprData(op="div", left=_PI, right=2)

_NEG_PI = OperationUnaryExprData(op="neg", operand=_PI)

_NEG_PI_OVER_2 = OperationUnaryExprData(op="neg", operand=_PI_OVER_2)

_PI_OVER_4 = OperationBinaryExprData(op="div", left=_PI, right=4)

_NEG_PI_OVER_4 = OperationUnaryExprData(op="neg", operand=_PI_OVER_4)

_RADIAN_ISCLOSE_TOLERANCE = 1e-8
_DEFAULT_PASSIVE_RESET_DURATION_PS = 1_000_000_000

# ── Internal helpers ──────────────────────────────────────────────────────────


def _unconditional(*steps: Any) -> OperationVariantData:
    """Single unconditional variant wrapping a sequence of operation steps."""
    return OperationVariantData(when=None, operation_steps=steps)


def _simple_operation(
    id: str,
    kind: OperationKind,
    interface: Literal["public", "private"],
    *steps: Any,
    parameters: tuple[OperationParameterData, ...] = (),
) -> OperationData:
    """OperationData with a single unconditional variant and optional parameters."""
    return OperationData(
        id=id,
        kind=kind,
        interface=interface,
        parameters=parameters,
        variants=(_unconditional(*steps),),
    )


def _native_operation(
    id: str,
    interface: Literal["public", "private"],
    *steps: Any,
    qubit_ids: tuple[str, ...],
    parameters: tuple[OperationParameterData, ...] = (),
) -> OperationData:
    """Native gate with one unconditional variant, which starts and ends with a qubit sync.

    The syncs cover ``qubit_ids``, the owner included, so the gate starts and finishes on
    aligned frames of all its qubits.
    """
    sync = QubitSyncOperationStepData(qubit_ids=frozenset(qubit_ids))
    return _simple_operation(
        id, "native", interface, sync, *steps, sync, parameters=parameters
    )


def _resolve_reset_methods(
    reset_methods: tuple[ResetData, ...],
    default_reset_method: str | None,
) -> tuple[tuple[ResetData, ...], str]:
    """Resolve reset methods and default method for operation generation."""
    if not reset_methods:
        reset_methods = (
            ResetData(
                type="passive",
                operation_name="passive_reset",
                attributes=(
                    AttributeEntry(
                        key="duration", value=_DEFAULT_PASSIVE_RESET_DURATION_PS
                    ),
                ),
            ),
        )

    methods_by_type = {method.type: method for method in reset_methods}

    if default_reset_method in methods_by_type:
        return reset_methods, default_reset_method
    if "passive" in methods_by_type:
        return reset_methods, "passive"
    return reset_methods, reset_methods[0].type


def _make_reset_private_operations(
    reset_methods: tuple[ResetData, ...],
    default_reset_method: str | None,
    ddrop_delay_ps: int | None = None,
) -> tuple[tuple[ResetData, ...], str, list[OperationData]]:
    """Build resolved reset methods and their corresponding private operations.

    :param reset_methods: Supported reset strategies (top-level canonical metadata).
    :param default_reset_method: Default reset method type selected from ``reset_methods``.
    :returns: Tuple of (resolved_reset_methods, resolved_default_reset_method,
        reset_private_ops).
    """
    resolved_reset_methods, resolved_default = _resolve_reset_methods(
        reset_methods,
        default_reset_method,
    )

    reset_private_ops: list[OperationData] = []
    for method in resolved_reset_methods:
        operation_name = method.operation_name
        if method.type == "passive":
            duration_attr = get_attribute_value(method.attributes, "duration")
            if duration_attr.value is None:
                raise ValueError(
                    f"Passive reset method {operation_name!r} has an explicit None duration"
                )
            else:
                duration = int(duration_attr.value)
            reset_private_ops.append(
                make_passive_reset_operation(
                    operation_id=operation_name,
                    duration_ps=duration,
                )
            )
        elif method.type == "ddrop":
            reset_private_ops.append(
                make_ddrop_reset_operation(
                    operation_id=operation_name,
                    delay_ps=ddrop_delay_ps,
                )
            )
        else:
            raise ValueError(f"Unsupported reset method type: {method.type}")

    return resolved_reset_methods, resolved_default, reset_private_ops


def _make_fixed_angle_rotation_gate(
    id: str, rotation_operation_id: str, theta: Any
) -> OperationData:
    """Public gate that applies the rotation ``rotation_operation_id`` at a fixed angle."""
    return _simple_operation(
        id,
        "gate",
        "public",
        OperationReferenceStepData(
            operation_id=rotation_operation_id, arguments=(("theta", theta),)
        ),
    )


def _z_ref(theta: Any) -> OperationReferenceStepData:
    """Rz rotation reference step with a symbolic theta argument."""
    return OperationReferenceStepData(operation_id="rz", arguments=(("theta", theta),))


def _z_wrap_variant(
    when: Any,
    op_id: str,
    pre_z: Any,
    post_z: Any,
) -> OperationVariantData:
    """Variant: Z(pre_z) → op → Z(post_z).

    Mirrors ``_apply_z_transform_on_operation`` in ``QuantumInstructionBuilder``.
    """
    return OperationVariantData(
        when=when,
        operation_steps=(
            _z_ref(pre_z),
            OperationReferenceStepData(operation_id=op_id),
            _z_ref(post_z),
        ),
    )


def _angle_is_close_to(
    theta_ref: OperationParameterRefData,
    target: Any,
    tol: float = _RADIAN_ISCLOSE_TOLERANCE,
) -> OperationComparisonPredicateData:
    """Predicate that ``theta`` is within ``tol`` radians of ``target``."""
    return OperationComparisonPredicateData(
        op="isclose", left=theta_ref, right=target, tolerance=tol
    )


def _x_pi_steps(has_x_pi: bool) -> tuple[OperationReferenceStepData, ...]:
    """Steps that play X(π): one ``x_pi`` pulse, or two ``x_pi_2`` pulses.

    :param has_x_pi: Whether the qubit plays X(π) as one calibrated ``x_pi`` pulse.
    """
    # Without a direct X(π), QuantumInstructionBuilder.X(π) plays U(π, −π/2, π/2):
    # rz(3π/2), X(π/2), X(π/2), rz(−π/2). The two x_pi_2 here differ from that only by a
    # global phase, so the rotation is the same.
    if has_x_pi:
        return (OperationReferenceStepData(operation_id="x_pi"),)
    return (OperationReferenceStepData(operation_id="x_pi_2"),) * 2


# ── Pulse primitives ──────────────────────────────────────────────────────────


def make_x_pi_2_operation() -> OperationData:
    """Return the X(π/2) pulse primitive.

    Applies a calibrated half-pi X pulse on the ``drive`` mode using the ``x_pi_2``
    waveform definition.
    """
    return _simple_operation(
        "x_pi_2",
        "primitive",
        "private",
        PulseOperationStepData(mode_id="drive", waveform_definition="x_pi_2"),
    )


def make_x_pi_operation() -> OperationData:
    """Return the X(π) pulse primitive.

    Applies a calibrated full-pi X pulse on the ``drive`` mode using the ``x_pi``
    waveform definition.
    """
    return _simple_operation(
        "x_pi",
        "primitive",
        "private",
        PulseOperationStepData(mode_id="drive", waveform_definition="x_pi"),
    )


# ── Parameterized rotation gates ─────────────────────────────────────────────
# These are the primary parameterized gates. Named gates (x, y, z, sx, …) are
# fixed-angle aliases defined in the next section.


def make_rz_gate(qubit_id: str, control_qubit_ids: tuple[str, ...] = ()) -> OperationData:
    """Return the Rz(θ) virtual rotation gate.

    The canonical parameterized Z-axis rotation. All named Z-axis gates (``z``,
    ``s``, ``sdg``, ``t``, ``tdg``) are fixed-angle aliases of this operation.

    Applies a virtual Rz rotation as reference-frame phase shifts on every mode at this
    qubit's frequency, mirroring :meth:`QuantumInstructionBuilder._hw_Z`:

    - ``drive`` (always).
    - ``{control}.cross_resonance`` and ``{control}.cross_resonance_cancellation``, for
      each control qubit that drives this qubit. The target owns both.

    No physical pulse is emitted; the runtime implements each step as a frame-offset
    update.

    :param qubit_id: Identifier of the qubit that owns the gate.
    :param control_qubit_ids: Identifiers of the qubits that drive this qubit.
    """
    theta_param = OperationParameterData(
        name="theta", type_expr="float", optional=True, default_value=_PI, units="radians"
    )
    _theta_ref = OperationParameterRefData(parameter="theta")

    mode_refs = (
        OperationModeReferenceData(mode_id="drive"),
        *(
            mode_ref
            for control_id in control_qubit_ids
            for mode_ref in _cross_resonance_modes(control_id)
        ),
    )
    return _native_operation(
        "rz",
        "public",
        *(
            PhaseShiftOperationStepData(mode_ref=mode_ref, phase=_theta_ref)
            for mode_ref in mode_refs
        ),
        qubit_ids=(qubit_id,),
        parameters=(theta_param,),
    )


def make_rx_gate() -> OperationData:
    """Return the Rx(θ) gate, which decomposes into ``sx``, ``x``, ``rz`` and ``u3``.

    The canonical parameterized X-axis rotation. ``sxdg`` is a fixed-angle alias of it.

    Variant selection:

    - θ ≈  π/2 → ``sx``
    - θ ≈ −π/2 → rz(−π) → ``sx`` → rz(π)
    - θ ≈  π → ``x``
    - θ ≈ −π → rz(−π) → ``x`` → rz(π)
    - default → decompose via ``u3`` gate

    Default angle is π.
    """
    theta_param = OperationParameterData(
        name="theta", type_expr="float", optional=True, default_value=_PI, units="radians"
    )
    _theta_ref = OperationParameterRefData(parameter="theta")

    return OperationData(
        id="rx",
        kind="gate",
        interface="public",
        parameters=(theta_param,),
        variants=(
            OperationVariantData(
                when=_angle_is_close_to(_theta_ref, _PI_OVER_2),
                operation_steps=(OperationReferenceStepData(operation_id="sx"),),
            ),
            _z_wrap_variant(
                when=_angle_is_close_to(_theta_ref, _NEG_PI_OVER_2),
                op_id="sx",
                pre_z=_NEG_PI,
                post_z=_PI,
            ),
            OperationVariantData(
                when=_angle_is_close_to(_theta_ref, _PI),
                operation_steps=(OperationReferenceStepData(operation_id="x"),),
            ),
            _z_wrap_variant(
                when=_angle_is_close_to(_theta_ref, _NEG_PI),
                op_id="x",
                pre_z=_NEG_PI,
                post_z=_PI,
            ),
            _unconditional(
                OperationReferenceStepData(
                    operation_id="u3",
                    arguments=(
                        ("theta", _theta_ref),
                        ("phi", _NEG_PI_OVER_2),
                        ("lambda", _PI_OVER_2),
                    ),
                ),
            ),
        ),
    )


def make_ry_gate() -> OperationData:
    """Return the Ry(θ) gate, which decomposes into ``sx``, ``x``, ``rz`` and ``u3``.

    The canonical parameterized Y-axis rotation. The named gate ``y`` is a
    fixed-angle alias of this operation.

    Variant selection mirrors the ``QuantumInstructionBuilder.Y`` dispatch:

    - θ ≈  π/2 → rz(−π/2) → sx → rz(π/2)
    - θ ≈ −π/2 → rz( π/2) → sx → rz(−π/2)
    - θ ≈  π → rz(−π/2) → x → rz(π/2)
    - θ ≈ −π → rz( π/2) → x → rz(−π/2)
    - default → decompose via ``u3(theta, phi=0, lambda=0)``

    Default angle is π.
    """
    theta_param = OperationParameterData(
        name="theta",
        type_expr="float",
        optional=True,
        default_value=_PI,
        units="radians",
    )
    _theta_ref = OperationParameterRefData(parameter="theta")

    return OperationData(
        id="ry",
        kind="gate",
        interface="public",
        parameters=(theta_param,),
        variants=(
            _z_wrap_variant(
                when=_angle_is_close_to(_theta_ref, _PI_OVER_2),
                op_id="sx",
                pre_z=_NEG_PI_OVER_2,
                post_z=_PI_OVER_2,
            ),
            _z_wrap_variant(
                when=_angle_is_close_to(_theta_ref, _NEG_PI_OVER_2),
                op_id="sx",
                pre_z=_PI_OVER_2,
                post_z=_NEG_PI_OVER_2,
            ),
            _z_wrap_variant(
                when=_angle_is_close_to(_theta_ref, _PI),
                op_id="x",
                pre_z=_NEG_PI_OVER_2,
                post_z=_PI_OVER_2,
            ),
            _z_wrap_variant(
                when=_angle_is_close_to(_theta_ref, _NEG_PI),
                op_id="x",
                pre_z=_PI_OVER_2,
                post_z=_NEG_PI_OVER_2,
            ),
            _unconditional(
                OperationReferenceStepData(
                    operation_id="u3",
                    arguments=(("theta", _theta_ref), ("phi", 0.0), ("lambda", 0.0)),
                ),
            ),
        ),
    )


# ── Named gate aliases ────────────────────────────────────────────────────────
# Fixed-angle aliases matching the QASM2 qelib1.inc gate set. Most delegate to the
# parameterized rotation gates above. sx plays its pulse, so it is native; x is native
# only when the qubit plays X(π) as one ``x_pi`` pulse.


def make_x_gate(qubit_id: str, has_x_pi: bool = True) -> OperationData:
    """Return the X (Pauli-X) gate.

    When the qubit plays X(π) as one ``x_pi``, ``x`` is native and plays it. Otherwise,
    it is a gate that calls ``sx`` twice.

    :param qubit_id: Identifier of the qubit that owns the gate.
    :param has_x_pi: Whether the qubit plays X(π) as one calibrated ``x_pi`` pulse.
    """
    if has_x_pi:
        return _native_operation(
            "x",
            "public",
            OperationReferenceStepData(operation_id="x_pi"),
            qubit_ids=(qubit_id,),
        )
    # Two sx differ from the legacy X(π) without a direct pulse only by a global phase;
    # see _x_pi_steps.
    return _simple_operation(
        "x", "gate", "public", *(OperationReferenceStepData(operation_id="sx"),) * 2
    )


def make_y_gate() -> OperationData:
    """Return the Y (Pauli-Y) gate: ry(π)."""
    return _make_fixed_angle_rotation_gate("y", "ry", _PI)


def make_z_gate() -> OperationData:
    """Return the Z (Pauli-Z) gate: rz(π)."""
    return _make_fixed_angle_rotation_gate("z", "rz", _PI)


def make_sx_operation(qubit_id: str) -> OperationData:
    """Return the native SX (√X) gate: one ``x_pi_2`` pulse.

    :param qubit_id: Identifier of the qubit that owns the gate.
    """
    return _native_operation(
        "sx",
        "public",
        OperationReferenceStepData(operation_id="x_pi_2"),
        qubit_ids=(qubit_id,),
    )


def make_sxdg_operation() -> OperationData:
    """Return the SXdg (√X†) gate: rx(−π/2)."""
    return _make_fixed_angle_rotation_gate("sxdg", "rx", _NEG_PI_OVER_2)


def make_s_operation() -> OperationData:
    """Return the S gate: rz(π/2)."""
    return _make_fixed_angle_rotation_gate("s", "rz", _PI_OVER_2)


def make_sdg_operation() -> OperationData:
    """Return the Sdg gate: rz(−π/2)."""
    return _make_fixed_angle_rotation_gate("sdg", "rz", _NEG_PI_OVER_2)


def make_t_operation() -> OperationData:
    """Return the T gate: rz(π/4)."""
    return _make_fixed_angle_rotation_gate("t", "rz", _PI_OVER_4)


def make_tdg_operation() -> OperationData:
    """Return the Tdg gate: rz(−π/4)."""
    return _make_fixed_angle_rotation_gate("tdg", "rz", _NEG_PI_OVER_4)


def make_u_gate() -> OperationData:
    """Return the ``u3`` gate, U(θ, φ, λ).

    Decomposition matches :meth:`QuantumInstructionBuilder.U` and is expressed in terms
    of the ``rz`` and ``sx`` gates.
    """
    theta_param = OperationParameterData(
        name="theta", type_expr="float", optional=True, units="radians"
    )
    phi_param = OperationParameterData(
        name="phi", type_expr="float", optional=True, units="radians"
    )
    lambda_param = OperationParameterData(
        name="lambda", type_expr="float", optional=True, units="radians"
    )
    _theta_ref = OperationParameterRefData(parameter="theta")
    _phi_ref = OperationParameterRefData(parameter="phi")
    _lambda_ref = OperationParameterRefData(parameter="lambda")

    return _simple_operation(
        "u3",
        "gate",
        "public",
        _z_ref(OperationBinaryExprData(op="add", left=_lambda_ref, right=_PI)),
        OperationReferenceStepData(operation_id="sx"),
        _z_ref(OperationBinaryExprData(op="sub", left=_PI, right=_theta_ref)),
        OperationReferenceStepData(operation_id="sx"),
        _z_ref(_phi_ref),
        parameters=(theta_param, phi_param, lambda_param),
    )


def make_had_operation() -> OperationData:
    """Return the Hadamard gate.

    Implemented as the sequence Z then ry(π/2), i.e. rz(π) followed by ry(π/2), matching
    :meth:`InstructionBuilder.had`.
    """
    return _simple_operation(
        "h",
        "gate",
        "public",
        OperationReferenceStepData(operation_id="z"),
        OperationReferenceStepData(operation_id="ry", arguments=(("theta", _PI_OVER_2),)),
    )


# ── Readout ───────────────────────────────────────────────────────────────────


def make_measure_operation(qubit_id: str) -> OperationData:
    """Return the measure gate.

    Sends a measurement pulse on the ``readout_measure`` mode (using the ``measure``
    waveform definition) and captures the qubit response on the ``readout_acquire`` mode
    (using the ``acquire`` acquire definition).

    :param qubit_id: Identifier of the qubit that owns the gate.
    """
    return _native_operation(
        "measure",
        "public",
        PulseOperationStepData(mode_id="readout_measure", waveform_definition="measure"),
        AcquireOperationStepData(mode_id="readout_acquire", acquire_definition="acquire"),
        qubit_ids=(qubit_id,),
    )


def make_passive_reset_operation(
    operation_id: str = "passive_reset",
    *,
    duration_ps: int,
) -> OperationData:
    """Return a passive reset operation.

    Passive reset is represented as a delay on the ``drive`` mode, with a
    fixed duration in picoseconds sourced from the canonical reset metadata.
    """
    return _simple_operation(
        operation_id,
        "primitive",
        "private",
        DelayOperationStepData(mode_id="drive", duration=duration_ps),
    )


def make_ddrop_reset_operation(
    operation_id: str = "ddrop_reset",
    *,
    delay_ps: int | None = None,
) -> OperationData:
    """Return a DDROP reset operation.

    Fires a simultaneous pulse on the qubit-side ``reset`` mode and the resonator-side
    ``readout_reset`` mode. When ``delay_ps`` is provided, a delay step is appended to
    each mode after the pulse.

    :param delay_ps: Post-pulse settling delay in picoseconds, sourced from the
        ddrop_reset calibration payload. Omit when no delay is calibrated.
    """
    steps: list[Any] = [
        PulseOperationStepData(mode_id="reset", waveform_definition="ddrop_reset"),
        PulseOperationStepData(mode_id="readout_reset", waveform_definition="ddrop_reset"),
    ]
    if delay_ps is not None:
        steps.append(DelayOperationStepData(mode_id="reset", duration=delay_ps))
        steps.append(DelayOperationStepData(mode_id="readout_reset", duration=delay_ps))
    return _simple_operation(operation_id, "primitive", "private", *steps)


def make_reset_operation(
    qubit_id: str,
    reset_methods: tuple[ResetData, ...] = (),
    default_reset_method: str | None = None,
) -> OperationData:
    """Return the public reset operation.

    The reset method is selected from top-level reset metadata: ``default_reset_method``
    identifies the method type, which is resolved against ``reset_methods`` and mapped to
    the method's ``operation_name`` attribute.

    :param qubit_id: Identifier of the qubit that owns the gate.
    """
    resolved_methods, resolved_default = _resolve_reset_methods(
        reset_methods,
        default_reset_method,
    )
    method = next(item for item in resolved_methods if item.type == resolved_default)

    return _native_operation(
        "reset",
        "public",
        OperationReferenceStepData(operation_id=method.operation_name),
        qubit_ids=(qubit_id,),
    )


# ── Multi-qubit gates ─────────────────────────────────────────────────────────


def _cross_resonance_modes(
    control_qubit_id: str, target_qubit_id: str | None = None
) -> tuple[OperationModeReferenceData, OperationModeReferenceData]:
    """Return references to the cross-resonance and cancellation modes of a coupling.

    The target owns both. Pass ``target_qubit_id`` to refer to them from the control.
    """
    return tuple(
        OperationModeReferenceData(
            mode_id=f"{control_qubit_id}.{suffix}", qubit_id=target_qubit_id
        )
        for suffix in ("cross_resonance", "cross_resonance_cancellation")
    )


def make_zx_pi_4_tones_operation(control_qubit_id: str) -> OperationData:
    """Return the tones of ZX(π/4), owned by the target qubit.

    Plays the ``zx_pi_4`` waveform on the cross-resonance and cancellation modes together.
    It exists because a pulse plays only on its owner's modes, and the target owns both;
    :func:`make_zx_operation` on the control references it.

    :param control_qubit_id: Identifier of the driving control qubit (e.g. ``"q0"``).
    """
    return _simple_operation(
        f"zx_pi_4_tones_{control_qubit_id}",
        "primitive",
        "private",
        *(
            PulseOperationStepData(mode_id=mode.mode_id, waveform_definition="zx_pi_4")
            for mode in _cross_resonance_modes(control_qubit_id)
        ),
    )


def make_zx_operation(
    target_qubit_id: str,
    own_qubit_id: str,
) -> OperationData:
    """Return the ZX(θ) cross-resonance primitive operation owned by the control qubit.

    Supports θ = π/4 and θ = −π/4, which are the only angles available in the
    :class:`~qat.ir.instruction_builder.QuantumInstructionBuilder`. For any other
    angle the unconditional fallback variant contains an :class:`ErrorOperationStepData`
    step that signals ``NotImplementedError`` at execution time.

    Variants (in evaluation order):

    1. ``isclose(θ, π/4)`` — plays ``zx_pi_4_tones_<control>`` on the target.
    2. ``isclose(θ, −π/4)`` — plays the same tones with a π phase shift on both tone
       modes before and after: the tones play with their phase inverted, and the second
       shift restores the frames. This is Z(π) on the target either side of ZX(π/4),
       without the shifts on the target's ``drive``, which cancel.
    3. (unconditional fallback) — raises ``NotImplementedError``; general ZX(θ) is not
       yet supported.

    The syncs before and after the tones cover both tone modes and both qubits'
    ``drive``, so drive pulses on either qubit do not overlap the tones.
    ``QuantumInstructionBuilder`` syncs every channel of both qubits; this syncs only
    those four.

    :param target_qubit_id: Identifier of the target (driven) qubit (e.g. ``"q1"``).
    :param own_qubit_id: Identifier of the owning control qubit (e.g. ``"q0"``).
    """
    _theta_ref = OperationParameterRefData(parameter="theta")
    tone_modes = _cross_resonance_modes(own_qubit_id, target_qubit_id)
    tone_sync = SyncOperationStepData(
        mode_refs=frozenset(
            {
                OperationModeReferenceData(mode_id="drive"),
                OperationModeReferenceData(qubit_id=target_qubit_id, mode_id="drive"),
                *tone_modes,
            }
        )
    )
    tones = (
        tone_sync,
        OperationReferenceStepData(
            operation_id=f"zx_pi_4_tones_{own_qubit_id}", qubit_id=target_qubit_id
        ),
        tone_sync,
    )
    phase_flips = tuple(
        PhaseShiftOperationStepData(mode_ref=mode_ref, phase=_PI) for mode_ref in tone_modes
    )

    return OperationData(
        id=f"zx_{target_qubit_id}",
        kind="primitive",
        interface="private",
        parameters=(
            OperationParameterData(name="theta", type_expr="float", units="radians"),
        ),
        variants=(
            OperationVariantData(
                when=_angle_is_close_to(_theta_ref, _PI_OVER_4), operation_steps=tones
            ),
            OperationVariantData(
                when=_angle_is_close_to(_theta_ref, _NEG_PI_OVER_4),
                operation_steps=(*phase_flips, *tones, *phase_flips),
            ),
            OperationVariantData(
                operation_steps=(
                    ErrorOperationStepData(
                        error_type="NotImplementedError",
                        message=(
                            "General ZX(θ) gate not yet implemented; "
                            "only ZX(±π/4) are supported."
                        ),
                    ),
                ),
            ),
        ),
    )


def make_ecr_operation(
    target_qubit_id: str, own_qubit_id: str, has_x_pi: bool = True
) -> OperationData:
    """Return the native ECR (echoed cross-resonance) gate targeting ``target_qubit_id``.

    Plays::

        ZX(π/4, ctrl→tgt) → X(π) pulses on ctrl → ZX(−π/4, ctrl→tgt)

    It calls the X(π) pulses directly, not the ``x`` gate, so it is native.

    :param target_qubit_id: Identifier of the target qubit (e.g. ``"q1"``).
    :param own_qubit_id: Identifier of the owning control qubit (e.g. ``"q0"``).
    :param has_x_pi: Whether the control plays X(π) as one calibrated ``x_pi`` pulse.
    """
    return _native_operation(
        f"ecr_{target_qubit_id}",
        "private",
        OperationReferenceStepData(
            operation_id=f"zx_{target_qubit_id}",
            arguments=(("theta", _PI_OVER_4),),
        ),
        *_x_pi_steps(has_x_pi),
        OperationReferenceStepData(
            operation_id=f"zx_{target_qubit_id}",
            arguments=(("theta", _NEG_PI_OVER_4),),
        ),
        qubit_ids=(own_qubit_id, target_qubit_id),
    )


def make_cnot_operation(target_qubit_id: str) -> OperationData:
    """Return a CNOT gate owned by the control qubit, targeting ``target_qubit_id``.

    Decomposes as::

        ECR(ctrl, tgt) → X(ctrl) → rz(ctrl, −π/2) → rx(tgt, −π/2)

    The ECR operation is referenced as ``ecr_{target_qubit_id}`` and must be defined
    as a separately-owned operation on the same control qubit.

    :param target_qubit_id: Identifier of the target qubit (e.g. ``"q1"``).
    """
    return _simple_operation(
        f"cnot_{target_qubit_id}",
        "gate",
        "public",
        OperationReferenceStepData(operation_id=f"ecr_{target_qubit_id}"),
        OperationReferenceStepData(operation_id="x"),
        _z_ref(_NEG_PI_OVER_2),
        OperationReferenceStepData(
            operation_id="rx",
            qubit_id=target_qubit_id,
            arguments=(("theta", _NEG_PI_OVER_2),),
        ),
    )


def _make_cz_operation(
    partner_qubit_id: str,
    hadamard: OperationReferenceStepData,
    cnot: OperationReferenceStepData,
) -> OperationData:
    """Wrap CNOT with a Hadamard on its target before and after."""
    return _simple_operation(
        f"cz_{partner_qubit_id}", "gate", "public", hadamard, cnot, hadamard
    )


def make_cz_operation(target_qubit_id: str) -> OperationData:
    """Return a CZ gate owned by the control qubit.

    Apply Hadamard to the target, then CNOT, then Hadamard to the same target. The CNOT is
    resolved on the control qubit that owns this operation. This defines the gate sequence,
    not a pulse schedule.

    :param target_qubit_id: Identifier of the CNOT target qubit.
    :returns: Public CZ gate with one unconditional variant.
    """
    return _make_cz_operation(
        target_qubit_id,
        OperationReferenceStepData(operation_id="h", qubit_id=target_qubit_id),
        OperationReferenceStepData(operation_id=f"cnot_{target_qubit_id}"),
    )


# ── Not yet implemented (builder raises NotImplementedError) ──────────────────


def make_swap_operation(target_qubit_id: str) -> OperationData:
    """Return a SWAP gate placeholder.

    Not yet implemented in :class:`~qat.ir.instruction_builder.QuantumInstructionBuilder`.
    The builder raises ``NotImplementedError`` for ``swap`` operations.

    :param target_qubit_id: Identifier of the target qubit.
    """
    return OperationData(
        id=f"swap_{target_qubit_id}",
        kind="gate",
        interface="public",
        parameters=(),
        variants=(
            OperationVariantData(
                operation_steps=(
                    ErrorOperationStepData(
                        error_type="NotImplementedError",
                        message=(
                            "SWAP gate not yet implemented in QuantumInstructionBuilder."
                        ),
                    ),
                ),
            ),
        ),
    )


def make_cy_operation(target_qubit_id: str) -> OperationData:
    """Return a CY (controlled-Y) gate placeholder.

    Not yet implemented in :class:`~qat.ir.instruction_builder.QuantumInstructionBuilder`.
    The builder raises ``NotImplementedError`` for ``cY`` operations.

    :param target_qubit_id: Identifier of the target qubit.
    """
    return OperationData(
        id=f"cy_{target_qubit_id}",
        kind="gate",
        interface="public",
        parameters=(),
        variants=(
            OperationVariantData(
                operation_steps=(
                    ErrorOperationStepData(
                        error_type="NotImplementedError",
                        message=(
                            "CY (controlled-Y) gate not yet implemented in "
                            "QuantumInstructionBuilder."
                        ),
                    ),
                ),
            ),
        ),
    )


def make_ccnot_operation(target_qubit_id: str, second_control_id: str) -> OperationData:
    """Return a CCNOT (Toffoli) gate placeholder.

    Not yet implemented in :class:`~qat.ir.instruction_builder.QuantumInstructionBuilder`.
    The builder raises ``NotImplementedError`` for ``ccnot`` operations.

    :param target_qubit_id: Identifier of the target qubit.
    :param second_control_id: Identifier of the second control qubit.
    """
    return OperationData(
        id=f"ccnot_{target_qubit_id}_{second_control_id}",
        kind="gate",
        interface="public",
        parameters=(),
        variants=(
            OperationVariantData(
                operation_steps=(
                    ErrorOperationStepData(
                        error_type="NotImplementedError",
                        message=(
                            "CCNOT (Toffoli) gate not yet implemented in "
                            "QuantumInstructionBuilder."
                        ),
                    ),
                ),
            ),
        ),
    )


def make_cswap_operation(target1_id: str, target2_id: str) -> OperationData:
    """Return a CSWAP (Fredkin) gate placeholder.

    Not yet implemented in :class:`~qat.ir.instruction_builder.QuantumInstructionBuilder`.
    The builder raises ``NotImplementedError`` for ``cswap`` operations.

    :param target1_id: Identifier of the first target qubit.
    :param target2_id: Identifier of the second target qubit.
    """
    return OperationData(
        id=f"cswap_{target1_id}_{target2_id}",
        kind="gate",
        interface="public",
        parameters=(),
        variants=(
            OperationVariantData(
                operation_steps=(
                    ErrorOperationStepData(
                        error_type="NotImplementedError",
                        message=(
                            "CSWAP (Fredkin) gate not yet implemented in "
                            "QuantumInstructionBuilder."
                        ),
                    ),
                ),
            ),
        ),
    )


# ── QASM2 alias gates ─────────────────────────────────────────────────────────
# These are the additional single-qubit gates defined in qelib1.inc that are not
# already covered by the core gate set above. All delegate to existing operations
# and add no new hardware requirements.


def make_u1_gate() -> OperationData:
    """Return the U1(λ) gate: rz(λ).

    ``u1(λ)`` in QASM2 ``qelib1.inc`` is equivalent to ``U(0, 0, λ)``, which
    reduces to a pure Z rotation. Implemented by delegating directly to ``rz``.

    :returns: A ``u1`` operation that forwards ``lambda`` to ``rz`` as the θ argument.
    """
    _lam_param = OperationParameterData(name="lambda", type_expr="float", units="radians")
    _lam_ref = OperationParameterRefData(parameter="lambda")
    return OperationData(
        id="u1",
        kind="gate",
        interface="public",
        parameters=(_lam_param,),
        variants=(
            _unconditional(
                OperationReferenceStepData(
                    operation_id="rz",
                    arguments=(("theta", _lam_ref),),
                )
            ),
        ),
    )


def make_u2_gate() -> OperationData:
    """Return the U2(φ, λ) gate: ``u3(π/2, φ, λ)``.

    ``u2(φ, λ)`` in QASM2 ``qelib1.inc`` is equivalent to ``U(π/2, φ, λ)``.

    :returns: A ``u2`` operation that delegates to ``u3`` with a fixed ``theta=π/2``.
    """
    _phi_param = OperationParameterData(name="phi", type_expr="float", units="radians")
    _lam_param = OperationParameterData(name="lambda", type_expr="float", units="radians")
    _phi_ref = OperationParameterRefData(parameter="phi")
    _lam_ref = OperationParameterRefData(parameter="lambda")
    return OperationData(
        id="u2",
        kind="gate",
        interface="public",
        parameters=(_phi_param, _lam_param),
        variants=(
            _unconditional(
                OperationReferenceStepData(
                    operation_id="u3",
                    arguments=(
                        ("theta", _PI_OVER_2),
                        ("phi", _phi_ref),
                        ("lambda", _lam_ref),
                    ),
                )
            ),
        ),
    )


def make_id_gate(qubit_id: str) -> OperationData:
    """Return the identity gate.

    ``id`` in QASM2 ``qelib1.inc`` is a no-op: its one variant only syncs the qubit.

    :param qubit_id: Identifier of the qubit that owns the gate.
    """
    return _native_operation("id", "public", qubit_ids=(qubit_id,))


def make_delay_operation(qubit_id: str) -> OperationData:
    """Return the ``delay`` operation.

    Delays the ``drive`` mode by ``duration`` picoseconds. Corresponds to the
    QASM3 ``delay`` statement and the
    :meth:`~qat.ir.instruction_builder.QuantumInstructionBuilder.delay` builder
    method.

    Duration is expressed in picoseconds as an integer, matching the canonical
    schema convention used by
    :class:`~qat.experimental.system_data.canonical.schema.DelayOperationStepData`.

    :param qubit_id: Identifier of the qubit that owns the gate.
    :returns: A ``delay`` operation with a single ``duration`` parameter forwarded
        to a :class:`~qat.experimental.system_data.canonical.schema.DelayOperationStepData`
        on the ``drive`` mode.
    """
    _duration_param = OperationParameterData(
        name="duration", type_expr="int", units="picoseconds"
    )
    _duration_ref = OperationParameterRefData(parameter="duration")
    return _native_operation(
        "delay",
        "public",
        DelayOperationStepData(mode_id="drive", duration=_duration_ref),
        qubit_ids=(qubit_id,),
        parameters=(_duration_param,),
    )


# ── Operation builder class ───────────────────────────────────────────────────


class DefaultOperationBuilder(AbstractOperationBuilder):
    """Builds the default transmon gate-set operation set for a single qubit.

    Each operation is a method that returns an
    :class:`~qat.experimental.system_data.canonical.schema.OperationData`
    instance.  Subclasses can override individual methods to customise or replace
    specific operations without touching the rest of the set — no knowledge of
    operation IDs is required.

    Topology parameters are supplied at construction time so all methods share
    consistent qubit context.

    Usage — default set::

        ops = DefaultOperationBuilder(
            qubit_id="q0",
            coupled_qubit_ids=("q1",),
            control_qubit_ids=("q2",),
            has_x_pi=True,
        ).build()

    Usage — subclass override::

        class CustomOperationBuilder(DefaultOperationBuilder):
            def make_z_operation(self) -> OperationData:
                return ...  # hardware-specific Z decomposition

        ops = CustomOperationBuilder(qubit_id="q0").build()

    Usage — data-level extension at the call site::

        ops = DefaultOperationBuilder(qubit_id="q0").build(
            extra_operations=(my_custom_gate,)
        )

    Constructor parameters are inherited from
    :class:`~qat.experimental.system_data.materialisers.operations.operation_builder.AbstractOperationBuilder`.
    """

    def __init__(
        self,
        qubit_id: str,
        coupled_qubit_ids: tuple[str, ...] = (),
        control_qubit_ids: tuple[str, ...] = (),
        has_x_pi: bool = True,
        reset_methods: tuple[ResetData, ...] = (),
        default_reset_method: str | None = None,
        ddrop_delay_ps: int | None = None,
    ) -> None:
        super().__init__(
            qubit_id=qubit_id,
            coupled_qubit_ids=coupled_qubit_ids,
            control_qubit_ids=control_qubit_ids,
            has_x_pi=has_x_pi,
        )
        self.reset_methods, self.default_reset_method = _resolve_reset_methods(
            reset_methods,
            default_reset_method,
        )
        self.ddrop_delay_ps = ddrop_delay_ps

    # ── Private/support single-qubit operations ──────────────────────────────

    def make_private_single_qubit_operations(self) -> tuple[OperationData, ...]:
        """Return the primitive operations that default gates reference."""
        _, _, reset_ops = _make_reset_private_operations(
            self.reset_methods,
            self.default_reset_method,
            self.ddrop_delay_ps,
        )

        return (
            make_x_pi_2_operation(),
            *((make_x_pi_operation(),) if self.has_x_pi else ()),
            *tuple(reset_ops),
        )

    def make_z_operation(self) -> OperationData:
        """Return the fixed-angle Z gate alias (rz(π))."""
        return make_z_gate()

    # ── Single-qubit gates ────────────────────────────────────────────────────

    def make_x_gate(self) -> OperationData:
        """Return the native X (Pauli-X) gate."""
        return make_x_gate(self.qubit_id, has_x_pi=self.has_x_pi)

    def make_y_gate(self) -> OperationData:
        """Return the Y (Pauli-Y) fixed-angle alias gate: ry(π)."""
        return make_y_gate()

    def make_u_gate(self) -> OperationData:
        """Return the U(θ,φ,λ) gate."""
        return make_u_gate()

    def make_had_operation(self) -> OperationData:
        """Return the Hadamard gate."""
        return make_had_operation()

    def make_sx_operation(self) -> OperationData:
        """Return the SX (√X) gate."""
        return make_sx_operation(self.qubit_id)

    def make_sxdg_operation(self) -> OperationData:
        """Return the SXdg (√X†) gate."""
        return make_sxdg_operation()

    def make_s_operation(self) -> OperationData:
        """Return the S gate."""
        return make_s_operation()

    def make_sdg_operation(self) -> OperationData:
        """Return the Sdg gate."""
        return make_sdg_operation()

    def make_t_operation(self) -> OperationData:
        """Return the T gate."""
        return make_t_operation()

    def make_tdg_operation(self) -> OperationData:
        """Return the Tdg gate."""
        return make_tdg_operation()

    # ── QASM2 aliases ─────────────────────────────────────────────────────────

    def make_rx_gate(self) -> OperationData:
        """Return the Rx(θ) gate."""
        return make_rx_gate()

    def make_ry_gate(self) -> OperationData:
        """Return the Ry(θ) gate."""
        return make_ry_gate()

    def make_rz_gate(self) -> OperationData:
        """Return the Rz(θ) gate."""
        return make_rz_gate(self.qubit_id, control_qubit_ids=self.control_qubit_ids)

    def make_u1_gate(self) -> OperationData:
        """Return the U1(λ) gate."""
        return make_u1_gate()

    def make_u2_gate(self) -> OperationData:
        """Return the U2(φ,λ) gate."""
        return make_u2_gate()

    def make_id_gate(self) -> OperationData:
        """Return the identity gate."""
        return make_id_gate(self.qubit_id)

    def make_delay_operation(self) -> OperationData:
        """Return the delay operation (duration in picoseconds)."""
        return make_delay_operation(self.qubit_id)

    # ── Readout / lifecycle ───────────────────────────────────────────────────

    def make_measure_operation(self) -> OperationData:
        """Return the measure operation."""
        return make_measure_operation(self.qubit_id)

    def make_initiate_operation(self) -> OperationData:
        """Return the initiate operation."""
        return make_initiate_operation(self.qubit_id)

    def make_reset_operation(self) -> OperationData:
        """Return the reset operation."""
        return make_reset_operation(
            self.qubit_id,
            reset_methods=self.reset_methods,
            default_reset_method=self.default_reset_method,
        )

    # ── Multi-qubit gates ─────────────────────────────────────────────────────

    def make_two_qubit_operations(self) -> tuple[OperationData, ...]:
        """Return topology-derived two-qubit operations for this qubit.

        Includes ZX, ECR and CNOT for each coupled target, ZX tones for each control, and
        one CZ for each partner.
        """
        operations: list[OperationData] = []
        for target_id in self.coupled_qubit_ids:
            operations.append(self.make_zx_operation(target_id))
            operations.append(self.make_ecr_operation(target_id))
            operations.append(self.make_cnot_operation(target_id))
        for ctrl_id in self.control_qubit_ids:
            operations.append(self.make_zx_pi_4_tones_operation(ctrl_id))
        for partner_id in dict.fromkeys((*self.coupled_qubit_ids, *self.control_qubit_ids)):
            operations.append(self.make_cz_operation(partner_id))
        return tuple(operations)

    def make_zx_pi_4_tones_operation(self, control_qubit_id: str) -> OperationData:
        """Return the ZX(π/4) tones driven by ``control_qubit_id``."""
        return make_zx_pi_4_tones_operation(control_qubit_id=control_qubit_id)

    def make_zx_operation(self, target_qubit_id: str) -> OperationData:
        """Return the ZX(θ) primitive operation targeting ``target_qubit_id``."""
        if self.qubit_id is None:
            raise ValueError(
                "qubit_id must be set on the builder to construct ZX operations."
            )
        return make_zx_operation(
            target_qubit_id=target_qubit_id, own_qubit_id=self.qubit_id
        )

    def make_ecr_operation(self, target_qubit_id: str) -> OperationData:
        """Return the ECR gate targeting ``target_qubit_id``."""
        return make_ecr_operation(
            target_qubit_id=target_qubit_id,
            own_qubit_id=self.qubit_id,
            has_x_pi=self.has_x_pi,
        )

    def make_cnot_operation(self, target_qubit_id: str) -> OperationData:
        """Return the CNOT gate targeting ``target_qubit_id``."""
        return make_cnot_operation(target_qubit_id=target_qubit_id)

    def make_cz_operation(self, partner_qubit_id: str) -> OperationData:
        """Return the CZ gate between this qubit and its partner.

        Use this qubit's CNOT when it drives the partner, even if the reverse coupling also
        exists. Otherwise use the partner's CNOT, applying both Hadamards to this qubit.

        :param partner_qubit_id: Identifier of a coupled target or control qubit.
        :returns: Public CZ gate owned by this qubit.
        """
        if partner_qubit_id in self.coupled_qubit_ids:
            return make_cz_operation(target_qubit_id=partner_qubit_id)
        return _make_cz_operation(
            partner_qubit_id,
            OperationReferenceStepData(operation_id="h"),
            OperationReferenceStepData(
                operation_id=f"cnot_{self.qubit_id}", qubit_id=partner_qubit_id
            ),
        )


# ── Convenience aggregates ────────────────────────────────────────────────────


def make_initiate_operation(qubit_id: str) -> OperationData:
    """Return the ``initiate`` operation.

    For the default transmon gate set this is a no-op: the qubit is assumed to
    be in a known ground state before a circuit begins and requires no explicit
    initialisation pulse.  Qubit types that do require active initialisation
    (e.g. spin qubits, cat qubits, or mid-circuit reset strategies) should
    override this with a concrete variant that drives the appropriate hardware
    sequence.

    :param qubit_id: Identifier of the qubit that owns the gate.
    """
    return _native_operation("initiate", "public", qubit_ids=(qubit_id,))


def make_default_operations(
    qubit_id: str,
    coupled_qubit_ids: tuple[str, ...] = (),
    control_qubit_ids: tuple[str, ...] = (),
    has_x_pi: bool = True,
    reset_methods: tuple[ResetData, ...] = (),
    default_reset_method: str | None = None,
    ddrop_delay_ps: int | None = None,
    extra_operations: tuple[OperationData, ...] = (),
) -> tuple[OperationData, ...]:
    """Return the full default operation set for a qubit.

    :param qubit_id: Identifier of the qubit that will own these operations.
    :param coupled_qubit_ids: Identifiers of qubits this qubit drives as the control
        qubit (e.g. ``("q1", "q2")``). Generates ZX, ECR, CNOT and CZ for each.
    :param control_qubit_ids: Identifiers of qubits that drive this qubit (i.e. this
        qubit is the target). Generates ZX tones and a CZ for each, without duplicating
        CZ for partners that this qubit also drives.
    :param has_x_pi: Whether the qubit plays X(π) as one calibrated ``x_pi`` pulse.
        Controls inclusion of ``x_pi``, and whether ``x`` and ``ecr_<t>`` play it or two
        ``x_pi_2``.
    :param reset_methods: Supported reset strategies (top-level canonical metadata).
    :param default_reset_method: Default reset method type selected from
        ``reset_methods``.
    :param ddrop_delay_ps: Post-pulse settling delay in picoseconds for DDROP reset,
        sourced from the ddrop_reset calibration payload. Omit when uncalibrated.
    :param extra_operations: Additional or replacement operations applied after the full
        default set (including topology-derived multi-qubit operations) is assembled.
        Any operation whose ``id`` matches a default replaces it in-place (last-wins);
        new IDs are appended.
    :returns: Tuple of canonical :class:`OperationData` instances.
    """
    return DefaultOperationBuilder(
        qubit_id=qubit_id,
        coupled_qubit_ids=coupled_qubit_ids,
        control_qubit_ids=control_qubit_ids,
        has_x_pi=has_x_pi,
        reset_methods=reset_methods,
        default_reset_method=default_reset_method,
        ddrop_delay_ps=ddrop_delay_ps,
    ).build(extra_operations=extra_operations)
