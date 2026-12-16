# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

import copy
import json
from math import pi

import pytest

from qat.experimental.system_data.canonical.schema import (
    AttributeEntry,
    DelayOperationStepData,
    OperationReferenceStepData,
    ResetData,
)
from qat.experimental.system_data.materialisers.boundary import materialise
from qat.experimental.system_data.materialisers.errors import (
    MaterialisationConsistencyError,
    MaterialisationIntegrityError,
)
from qat.experimental.system_data.materialisers.purr.materialisers.capabilities import (
    _build_acquire_limit,
    _build_acquire_modes,
    _build_reset_methods,
)
from qat.experimental.system_data.materialisers.purr.materialisers.common import (
    _as_complex,
    _as_float,
    _hz_to_int,
    _seconds_to_picoseconds,
)
from qat.experimental.system_data.materialisers.purr.materialisers.couplings import (
    _build_couplings,
)
from qat.experimental.system_data.materialisers.purr.materialisers.external_resources import (
    ExternalResourceRegistry,
)
from qat.experimental.system_data.materialisers.purr.materialisers.postprocess import (
    _build_post_process_method,
    _normalise_ml_offset,
    _normalise_ml_states,
    _normalise_ml_transform,
    _parse_linear_method_from_mean_z_map_args,
    _parse_max_likelihood_method,
    _parse_post_process_method_payload,
)
from qat.experimental.system_data.materialisers.purr.materialisers.qubits import (
    _build_acquire_definitions_for_mode,
    _build_mode_from_pulse_view,
    _build_operations,
    _build_qubit_modes,
    _build_qubits,
    _build_readout_probability,
    _build_shape_name_and_parameters,
    _build_waveform_data,
    _build_waveforms_for_mode,
    _resolve_resonator_payload,
)
from qat.experimental.system_data.materialisers.purr.materialisers.signal_paths import (
    _build_channels,
    _build_oscillators,
    _build_port_block_bounds,
    _build_ports,
    _register_external_resource_from_payload,
)
from qat.experimental.waveforms.shapes.blackman import BlackmanWaveformShape
from qat.experimental.waveforms.shapes.gaussian import GaussianWaveformShape
from qat.experimental.waveforms.shapes.gaussian_square import GaussianSquareWaveformShape
from qat.experimental.waveforms.shapes.rounded_square import RoundedSquareWaveformShape
from qat.experimental.waveforms.shapes.sech import SechWaveformShape
from qat.experimental.waveforms.shapes.setup_hold import SetupHoldWaveformShape
from qat.experimental.waveforms.shapes.sinusoidal import SinusoidalWaveformShape
from qat.experimental.waveforms.shapes.soft_square import SoftSquareWaveformShape
from qat.experimental.waveforms.shapes.square import SquareWaveformShape
from qat.purr.backends.echo import get_default_echo_hardware
from qat.purr.compiler.devices import ChannelType


def _synthetic_quantum_devices():
    return {
        "q0": {
            "id": "q0",
            "index": 0,
            "measure_device": {"id": "r0"},
            "pulse_channels": {
                "drive": {
                    "pulse_channel": {
                        "id": "ch_q0_drive",
                        "frequency": 5.0e9,
                        "scale": 0.5,
                        "physical_channel": {"id": "p_q0"},
                    }
                },
                "acquire": {
                    "pulse_channel": {
                        "id": "ch_q0_acq",
                        "frequency": 6.0e9,
                        "physical_channel": {"id": "p_r0"},
                    }
                },
            },
            "pulse_hw_x_pi_2": {"shape": "square", "width": 20e-9, "amp": 0.2},
            "pulse_hw_x_pi": {"shape": "square", "width": 40e-9, "amp": 0.4},
            "measure_acquire": {
                "delay": 10e-9,
                "width": 40e-9,
                "sync": True,
                "weights": [1.0, 0.0],
            },
            "post_process_method": {
                "method": "max_likelihood",
                "states": {
                    "0": {"location": 1 + 0j, "label": "g"},
                    "1": {"location": -1 + 0j, "label": "e"},
                },
                "noise_est": 1.0,
                "p_min": 0.0,
            },
        },
        "r0": {
            "id": "r0",
            "pulse_channels": {
                "measure": {
                    "pulse_channel": {
                        "id": "ch_r0_measure",
                        "frequency": 6.0e9,
                        "physical_channel": {"id": "p_r0"},
                    }
                }
            },
        },
    }


def _synthetic_physical_channels():
    return {
        "p_q0": {
            "id": "p_q0",
            "sample_time": 1e-9,
            "block_size": 4,
            "baseband": {"id": "bb_q"},
            "instrument_type": "port",
            "acquire_allowed": False,
            "native_waveform_shapes": ["square"],
        },
        "p_r0": {
            "id": "p_r0",
            "sample_time": 1e-9,
            "pulse_duration_min": 8e-9,
            "pulse_duration_max": 80e-9,
            "baseband": {"id": "bb_r"},
            "acquire_allowed": True,
        },
    }


def test_common_coercion_helpers_cover_numeric_and_default_paths():
    assert _seconds_to_picoseconds(1e-9) == 1000
    assert _seconds_to_picoseconds(None) is None
    assert _hz_to_int(5.2) == 5
    assert _hz_to_int(None) is None
    assert _as_complex(2) == complex(2, 0)
    assert _as_complex("bad", default=1 + 2j) == complex(1, 2)
    assert _as_float(3) == 3.0
    assert _as_float("bad", default=4.5) == 4.5


def test_capability_builders_cover_empty_and_default_resolution_paths():
    empty_modes, empty_default_mode = _build_acquire_modes([], None)
    assert empty_modes == ()
    assert empty_default_mode is None

    empty_resets, empty_default_reset = _build_reset_methods([], None, None)
    assert empty_resets == ()
    assert empty_default_reset is None

    assert _build_acquire_limit(None) == -1
    assert _build_acquire_limit(10) == 10

    modes, default_mode = _build_acquire_modes(["integrator"], None)
    assert len(modes) == 1
    assert default_mode == "integrator"

    reset_methods, default_reset = _build_reset_methods(["active"], None, None)
    assert len(reset_methods) == 1
    assert default_reset == "active"

    methods, resolved_default = _build_reset_methods(["passive"], None, 1e-6)
    assert methods[0].type == "passive"
    assert methods[0].operation_name == "passive_reset"
    assert resolved_default == "passive"


def test_external_resource_registry_merges_and_orders_resources():
    registry = ExternalResourceRegistry()
    assert registry.register(resource_id=None) is None
    registry.register(resource_id="resA", object_type="cluster", attributes={"a": 1})
    registry.register(resource_id="resA", object_type=None, attributes={"a": 2, "b": 3})
    registry.register(resource_id="resB", object_type="awg", attributes={})

    resources = registry.to_tuple()
    assert [resource.id for resource in resources] == ["resA", "resB"]
    res_a = resources[0]
    assert res_a.object_type == "cluster"
    attrs = {entry.key: entry.value for entry in res_a.attributes}
    assert attrs == {"a": 1, "b": 3}

    registry.register(resource_id="resC", object_type=None, attributes={"x": 1})
    registry.register(resource_id="resC", object_type="scope", attributes={"y": 2})
    resources = registry.to_tuple()
    res_c = [resource for resource in resources if resource.id == "resC"][0]
    assert res_c.object_type == "scope"


def test_signal_path_builders_cover_ports_oscillators_and_channels():
    registry = ExternalResourceRegistry()
    physical_channels = _synthetic_physical_channels()
    quantum_devices = _synthetic_quantum_devices()
    basebands = {
        "bb_q": {"id": "bb_q", "frequency": 5.0e9, "instrument_type": "oscillator"},
        "bb_r": {"id": "bb_r", "_frequency": 6.0e9},
    }

    ports = _build_ports(physical_channels, registry)
    oscillators = _build_oscillators(basebands, registry)
    channels = _build_channels(
        quantum_devices=quantum_devices,
        physical_channels=physical_channels,
    )

    assert len(ports) == 2
    assert len(oscillators) == 2
    assert len(channels) >= 2
    assert {channel.port_id for channel in channels} == {"p_q0", "p_r0"}


def test_coupling_builder_covers_valid_and_invalid_entries():
    quantum_devices = {
        "q0": {"id": "q0", "index": 0},
        "q1": {"id": "q1", "index": 1},
    }
    couplings = _build_couplings(
        qubit_direction_couplings=[{"direction": [0, 1], "quality": 0.97}],
        quantum_devices=quantum_devices,
    )

    assert len(couplings) == 1
    assert couplings[0].source_qubit_id == "q0"
    assert couplings[0].target_qubit_id == "q1"

    with pytest.raises(MaterialisationIntegrityError, match="2-element integer list"):
        _build_couplings(
            qubit_direction_couplings=[{"direction": [0]}],
            quantum_devices=quantum_devices,
        )

    with pytest.raises(MaterialisationIntegrityError, match="must be a dictionary"):
        _build_couplings(
            qubit_direction_couplings=["bad"],
            quantum_devices=quantum_devices,
        )

    with pytest.raises(MaterialisationConsistencyError, match="unknown qubit index"):
        _build_couplings(
            qubit_direction_couplings=[{"direction": [0, 2]}],
            quantum_devices=quantum_devices,
        )


def test_post_process_builder_prefers_new_method_and_falls_back_to_legacy(caplog):
    payload = {
        "id": "q0",
        "post_process_method": {
            "method": "max_likelihood",
            "states": {
                "0": {"location": 1 + 0j},
                "1": {"location": -1 + 0j},
            },
        },
        "mean_z_map_args": [1 + 0j, 0 + 0j],
    }
    method = _build_post_process_method(payload, "acquire")
    assert method is not None

    fallback_payload = {
        "id": "q1",
        "post_process_method": {"method": "max_likelihood", "states": "bad"},
        "mean_z_map_args": [1 + 0j, 0 + 0j],
    }
    with pytest.raises(MaterialisationIntegrityError, match="non-empty mapping"):
        _build_post_process_method(fallback_payload, "acquire")


def test_qubit_builder_materialises_modes_and_readout_probability():
    quantum_devices = _synthetic_quantum_devices()
    error_mitigation = {
        "readout_mitigation": {
            "linear": {
                "0": {
                    "0|0": 0.99,
                    "1|0": 0.01,
                    "0|1": 0.02,
                    "1|1": 0.98,
                }
            }
        }
    }

    qubits = _build_qubits(
        quantum_devices=quantum_devices,
        error_mitigation=error_mitigation,
    )

    assert len(qubits) == 1
    qubit = qubits[0]
    assert qubit.id == "q0"
    assert len(qubit.modes) >= 2
    assert qubit.readout_probability is not None


def test_build_qubits_propagates_reset_methods_into_operations():
    """Verify reset_methods/default_reset_method reach the per-qubit operation set."""

    quantum_devices = {
        "q0": {
            "id": "q0",
            "index": 0,
            "pulse_channels": {"drive": {"pulse_channel": {"id": "ch_q0_drive"}}},
            "pulse_hw_x_pi_2": {"shape": "square", "width": 20e-9, "amp": 0.2},
        }
    }

    qubits = _build_qubits(
        quantum_devices=quantum_devices,
        error_mitigation=None,
        reset_methods=(
            ResetData(
                type="passive",
                operation_name="passive_reset",
                attributes=(AttributeEntry(key="duration", value=500_000_000),),
            ),
            ResetData(type="ddrop", operation_name="ddrop_reset", attributes=()),
        ),
        default_reset_method="ddrop",
    )

    op_ids = {op.id for op in qubits[0].operations}
    assert "reset" in op_ids
    assert "ddrop_reset" in op_ids

    reset_op = next(op for op in qubits[0].operations if op.id == "reset")
    _, step, _ = reset_op.variants[0].operation_steps
    assert isinstance(step, OperationReferenceStepData)
    assert step.operation_id == "ddrop_reset"


def test_build_operations_adds_topology_derived_operations_with_target_owned_crc():
    control_payload = {
        "id": "q0",
        "pulse_channels": {
            "drive": {"pulse_channel": {"id": "ch_q0_drive"}},
            "q1.cross_resonance": {"pulse_channel": {"id": "ch_q0_cr_q1"}},
            "q2.cross_resonance": {"pulse_channel": {"id": "ch_q0_cr_q2"}},
        },
        "pulse_hw_x_pi_2": {"shape": "square", "width": 20e-9, "amp": 0.2},
        "pulse_hw_x_pi": {"shape": "square", "width": 40e-9, "amp": 0.4},
    }

    target_payload = {
        "id": "q1",
        "pulse_channels": {
            "drive": {"pulse_channel": {"id": "ch_q1_drive"}},
            "q0.cross_resonance_cancellation": {
                "pulse_channel": {"id": "ch_q1_crc_from_q0"}
            },
        },
        "pulse_hw_x_pi_2": {"shape": "square", "width": 20e-9, "amp": 0.2},
        "pulse_hw_x_pi": {"shape": "square", "width": 40e-9, "amp": 0.4},
    }

    control_operations = _build_operations(control_payload)
    control_operation_ids = {operation.id for operation in control_operations}

    target_operations = _build_operations(target_payload)
    target_operation_ids = {operation.id for operation in target_operations}

    assert {
        f"{op}_{target}" for op in ("zx", "ecr", "cnot") for target in ("q1", "q2")
    }.issubset(control_operation_ids)
    assert "zx_pi_4_tones_q0" in target_operation_ids


def test_build_operations_omits_x_pi_when_uncalibrated():
    """Without a calibrated X(π) pulse there is no ``x_pi``, and ``x`` calls ``sx``
    twice."""
    qubit_payload = {
        "id": "q0",
        "pulse_channels": {"drive": {"pulse_channel": {"id": "ch_q0_drive"}}},
        "pulse_hw_x_pi_2": {"shape": "square", "width": 20e-9, "amp": 0.2},
    }

    operations = _build_operations(qubit_payload)

    assert "x_pi" not in {operation.id for operation in operations}
    assert _x_references(qubit_payload) == {"sx"}


def test_build_operations_extracts_ddrop_delay_from_payload():
    """Verify _build_operations reads ddrop delay and embeds it in the ddrop operation."""

    qubit_payload = {
        "id": "q0",
        "pulse_channels": {"drive": {"pulse_channel": {"id": "ch_q0_drive"}}},
        "pulse_hw_x_pi_2": {"shape": "square", "width": 20e-9, "amp": 0.2},
        "ddrop_reset": {
            "shape": "square",
            "width": 20e-9,
            "qubit_amp": 0.3,
            "delay": 100e-9,
        },
    }

    operations = _build_operations(
        qubit_payload,
        reset_methods=(
            ResetData(type="ddrop", operation_name="ddrop_reset", attributes=()),
        ),
        default_reset_method="ddrop",
    )
    ddrop_op = next(op for op in operations if op.id == "ddrop_reset")
    delay_steps = [
        s
        for s in ddrop_op.variants[0].operation_steps
        if isinstance(s, DelayOperationStepData)
    ]
    assert len(delay_steps) == 2
    assert all(s.duration == 100_000 for s in delay_steps)


def test_build_operations_ddrop_without_delay_emits_no_delay_steps():
    """Verify ddrop_reset without a delay field produces only pulse steps."""

    qubit_payload = {
        "id": "q0",
        "pulse_channels": {"drive": {"pulse_channel": {"id": "ch_q0_drive"}}},
        "pulse_hw_x_pi_2": {"shape": "square", "width": 20e-9, "amp": 0.2},
        "ddrop_reset": {"shape": "square", "width": 20e-9, "qubit_amp": 0.3},
    }

    operations = _build_operations(
        qubit_payload,
        reset_methods=(
            ResetData(type="ddrop", operation_name="ddrop_reset", attributes=()),
        ),
        default_reset_method="ddrop",
    )
    ddrop_op = next(op for op in operations if op.id == "ddrop_reset")
    delay_steps = [
        s
        for s in ddrop_op.variants[0].operation_steps
        if isinstance(s, DelayOperationStepData)
    ]
    assert delay_steps == []


def test_postprocess_parser_helpers_cover_success_and_rejection_paths():
    assert _parse_linear_method_from_mean_z_map_args([1 + 0j, 0 + 0j]) is not None
    with pytest.raises(MaterialisationIntegrityError, match="mean_z_map_args"):
        _parse_linear_method_from_mean_z_map_args([1])

    assert _normalise_ml_states({"0": {"location": 1.0}}) is not None
    with pytest.raises(MaterialisationIntegrityError, match="integer-like"):
        _normalise_ml_states({"bad": {"location": 1.0}})
    assert _normalise_ml_transform([[1.0, 0.0], [0.0, 1.0]]) is not None
    with pytest.raises(MaterialisationIntegrityError, match="2x2 numeric matrix"):
        _normalise_ml_transform([1.0])
    assert _normalise_ml_offset([0.0, 1.0]) == (0.0, 1.0)
    with pytest.raises(MaterialisationIntegrityError, match="2-element numeric vector"):
        _normalise_ml_offset([0.0])

    assert _parse_max_likelihood_method({"states": {"0": {"location": 1.0}}}) is not None
    with pytest.raises(MaterialisationIntegrityError, match="noise_est and p_min"):
        _parse_max_likelihood_method({"states": {"0": {"location": 1.0}}, "noise_est": "x"})

    with pytest.raises(
        MaterialisationIntegrityError, match="Unsupported post_process_method"
    ):
        _parse_post_process_method_payload({"method": "unknown"})
    with pytest.raises(MaterialisationIntegrityError, match="must be a mapping"):
        _parse_post_process_method_payload("bad")
    assert (
        _parse_post_process_method_payload(
            {
                "method": "linear_map_complex_to_real",
                "mean_z_map_args": [1 + 0j, 0 + 0j],
            }
        )
        is not None
    )

    with pytest.raises(
        MaterialisationIntegrityError, match="state entries must be mappings"
    ):
        _normalise_ml_states({"0": "bad"})
    with pytest.raises(MaterialisationIntegrityError, match="location must be numeric"):
        _normalise_ml_states({"0": {"location": "bad"}})
    with pytest.raises(MaterialisationIntegrityError, match="label must be a string"):
        _normalise_ml_states({"0": {"location": 1, "label": 7}})

    with pytest.raises(MaterialisationIntegrityError, match="2x2 numeric matrix"):
        _parse_max_likelihood_method(
            {
                "states": {"0": {"location": 1.0}},
                "transform": [1],
            }
        )
    with pytest.raises(MaterialisationIntegrityError, match="2-element numeric vector"):
        _parse_max_likelihood_method(
            {
                "states": {"0": {"location": 1.0}},
                "offset": [1],
            }
        )


def test_post_process_builder_returns_none_for_non_acquire_and_unparseable_inputs(caplog):
    payload = {
        "id": "q0",
        "post_process_method": {"method": "max_likelihood", "states": "bad"},
    }
    assert _build_post_process_method(payload, "drive") is None
    with pytest.raises(MaterialisationIntegrityError, match="non-empty mapping"):
        _build_post_process_method(payload, "acquire")


def test_postprocess_additional_strict_branches_are_covered():
    assert _parse_post_process_method_payload(None) is None

    with pytest.raises(MaterialisationIntegrityError, match="values must be numeric"):
        _parse_linear_method_from_mean_z_map_args([1 + 0j, "bad"])

    with pytest.raises(MaterialisationIntegrityError, match="requires a non-empty states"):
        _parse_max_likelihood_method({"states": None})

    with pytest.raises(MaterialisationIntegrityError, match="method must be a string"):
        _parse_post_process_method_payload({"method": 123})

    legacy_only_payload = {
        "id": "q0",
        "mean_z_map_args": [1 + 0j, 0 + 0j],
    }
    assert _build_post_process_method(legacy_only_payload, "acquire") is not None


def test_qubit_waveform_and_mode_helpers_cover_additional_branches():
    qubit_payload = {
        "id": "q0",
        "index": 0,
        "pulse_hw_x_pi_2": {"shape": "square", "width": 20e-9, "amp": 0.2},
        "pulse_hw_x_pi": {"shape": "square", "width": 40e-9, "amp": 0.4},
        "pulse_measure": {"shape": "square", "width": 80e-9, "amp": 0.5},
        "pulse_hw_zx_pi_4": {"q1": {"shape": "square", "width": 10e-9, "amp": 0.2}},
        "ddrop_reset": {
            "shape": "square",
            "width": 20e-9,
            "qubit_amp": 0.3,
            "res_amp": 0.4,
        },
        "measure_acquire": {"delay": 10e-9, "width": 20e-9, "weights": [1.0, "x"]},
    }

    assert len(_build_waveforms_for_mode(qubit_payload, "second_state", {})) == 2
    assert len(_build_waveforms_for_mode(qubit_payload, "measure", {})) == 1
    assert len(_build_waveforms_for_mode(qubit_payload, "reset", {}, is_readout=False)) == 1
    assert len(_build_waveforms_for_mode(qubit_payload, "reset", {}, is_readout=True)) == 1
    assert (
        len(
            _build_waveforms_for_mode(
                qubit_payload,
                "freq_shift",
                {"amp": 0.2, "phase": 0.1},
            )
        )
        == 1
    )
    assert _build_waveforms_for_mode(qubit_payload, "acquire", {}) == ()


def test_qubit_helpers_cover_resonator_fallback_and_filtered_weights():
    quantum_devices = {
        "q0": {
            "id": "q0",
            "index": 0,
            "measure_device": {"id": "r0"},
            "measure_acquire": {
                "delay": 10e-9,
                "width": 20e-9,
                "sync": True,
                "weights": {"samples": [1.0, "bad", 2.0]},
            },
        },
        "r0": {
            "id": "r0",
            "pulse_channels": {
                "measure": {
                    "pulse_channel": {
                        "id": "ch_r0_measure",
                        "frequency": 6.0e9,
                        "physical_channel": {"id": "p_r0"},
                    }
                }
            },
        },
    }

    resonator = _resolve_resonator_payload(
        qubit_payload=quantum_devices["q0"],
        quantum_devices=quantum_devices,
    )
    assert resonator is not None
    assert resonator["id"] == "r0"

    acquire_definitions = _build_acquire_definitions_for_mode(
        quantum_devices["q0"], "acquire"
    )
    assert acquire_definitions is not None
    assert acquire_definitions[0].weights == (1.0, 2.0)

    assert (
        _build_readout_probability(
            error_mitigation={"readout_mitigation": {"linear": {"0": {"bad": 1.0}}}},
            qubit_payload={"index": 0},
        )
        is None
    )

    assert (
        _build_waveforms_for_mode({"ddrop_reset": {}}, "reset", {}, is_readout=False) == ()
    )

    acquire_defs = _build_acquire_definitions_for_mode(quantum_devices["q0"], "macq")
    assert acquire_defs is not None
    assert acquire_defs[0].weights == (1.0, 2.0)
    assert _build_acquire_definitions_for_mode(quantum_devices["q0"], "drive") is None

    mode = _build_mode_from_pulse_view(
        qubit_payload=quantum_devices["q0"],
        pulse_key="drive",
        pulse_view={"pulse_channel": {"id": "ch0"}},
        mode_id="drive",
    )
    assert mode is not None
    assert (
        _build_mode_from_pulse_view(
            qubit_payload=quantum_devices["q0"],
            pulse_key="drive",
            pulse_view={"pulse_channel": {}},
            mode_id="drive",
        )
        is None
    )

    warn_waveforms = _build_waveforms_for_mode(quantum_devices["q0"], "unknown_mode", {})
    assert warn_waveforms == ()


@pytest.mark.parametrize(
    "is_readout, expected_amp",
    [
        (False, 0.3),
        (True, 0.4),
    ],
)
def test_qubit_reset_waveform_helper_uses_available_amplitude(is_readout, expected_amp):
    qubit_payload = {
        "id": "q0",
        "index": 0,
        "ddrop_reset": {
            "shape": "square",
            "width": 20e-9,
            "qubit_amp": 0.3,
            "res_amp": 0.4,
        },
    }

    reset_waveforms = _build_waveforms_for_mode(
        qubit_payload,
        "reset",
        {},
        is_readout=is_readout,
    )

    assert len(reset_waveforms) == 1
    assert reset_waveforms[0].amp == pytest.approx(expected_amp)


@pytest.mark.parametrize(
    "qubit_payload, is_readout",
    [
        (
            {
                "id": "q0",
                "index": 0,
                "ddrop_reset": {
                    "shape": "square",
                    "width": 20e-9,
                    "res_amp": 0.4,
                },
            },
            False,
        ),
        (
            {
                "id": "q0",
                "index": 0,
                "ddrop_reset": {
                    "shape": "square",
                    "width": 20e-9,
                    "qubit_amp": 0.3,
                    "res_amp": None,
                },
            },
            True,
        ),
        (
            {
                "id": "q0",
                "index": 0,
                "ddrop_reset": {
                    "shape": "square",
                    "width": 20e-9,
                },
            },
            False,
        ),
        (
            {
                "id": "q0",
                "index": 0,
                "ddrop_reset": {
                    "shape": "square",
                    "width": 20e-9,
                },
            },
            True,
        ),
    ],
)
def test_qubit_reset_waveform_helper_skips_missing_or_none_amplitudes(
    qubit_payload, is_readout
):
    assert (
        _build_waveforms_for_mode(qubit_payload, "reset", {}, is_readout=is_readout) == ()
    )


def test_build_shape_returns_none_when_width_is_none():
    """Tests shapes the can and cannot be built with width=None."""
    assert _build_shape_name_and_parameters("square", 0.2, None, {}) is not None
    assert _build_shape_name_and_parameters("gaussian_square", 0.2, None, {}) is None


def test_build_shape_returns_none_when_amp_is_none():
    """Tests shapes the can and cannot be built with amp=None."""
    assert _build_shape_name_and_parameters("setup_hold", None, 100e-9, {}) is None
    assert _build_shape_name_and_parameters("gaussian", None, 100e-9, {}) is not None


def test_build_shape_returns_none_when_shape_is_none():
    assert _build_shape_name_and_parameters(None, 0.2, 100e-9, {}) is None


def test_build_shape_returns_none_for_unknown_shape_default_case():
    assert _build_shape_name_and_parameters("unknown_shape", 0.2, 100e-9, {}) is None


def test_build_waveform_data_returns_none_when_shape_unrecognised():
    assert (
        _build_waveform_data("w", {"shape": "custom_shape", "width": 100e-9, "amp": 0.2})
        is None
    )


def test_build_waveforms_for_mode_silently_drops_waveform_when_shape_returns_none():
    """When _build_waveform_data returns None (e.g. width missing for a shape that needs
    it), _build_waveforms_for_mode must drop the waveform rather than propagate None."""
    qubit_payload = {
        "id": "q0",
        # soft_square with no width — _build_shape returns None
        "pulse_hw_x_pi_2": {"shape": "soft_square", "amp": 0.2},
        # valid second waveform that should still be included
        "pulse_hw_x_pi": {"shape": "square", "width": 40e-9, "amp": 0.4},
    }
    waveforms = _build_waveforms_for_mode(qubit_payload, "drive", {})
    assert all(w is not None for w in waveforms)
    assert len(waveforms) == 1
    assert waveforms[0].id == "x_pi"


def test_drag_gaussian_maps_beta_to_drag_and_ignores_drag_field():
    """For drag_gaussian, beta is mapped to WaveformData.drag; the drag field is ignored
    even when both beta and drag are present."""
    waveform_data = _build_waveform_data(
        "test_wf",
        {
            "shape": "drag_gaussian",
            "width": 100e-9,
            "amp": 0.2,
            "rise": 5e-9,
            "beta": 0.25,
            "drag": 0.99,
        },
    )
    assert waveform_data is not None
    assert waveform_data.drag == 0.25
    assert waveform_data.shape == "gaussian"


def test_other_shapes_use_drag_not_beta():
    """For non-drag_gaussian shapes, drag parameter should be used (not beta)."""
    waveform_data = _build_waveform_data(
        "test_wf",
        {"shape": "square", "width": 100e-9, "amp": 0.2, "drag": 0.15, "beta": 0.99},
    )
    assert waveform_data is not None
    # drag should be used, not beta
    assert waveform_data.drag == 0.15


@pytest.mark.parametrize(
    (
        "shape,width,amp,extra_parameters,expected_shape,expected_parameter_names,"
        "factory_shape_builder"
    ),
    [
        (
            "blackman",
            100e-9,
            0.2,
            {},
            "blackman",
            set(),
            lambda width, amp, params: BlackmanWaveformShape(),
        ),
        (
            "cos",
            100e-9,
            0.2,
            {"frequency": 25e6, "internal_phase": 0.1},
            "sinusoidal",
            {"internal_phase", "number_of_periods"},
            lambda width, amp, params: SinusoidalWaveformShape.from_frequency(
                frequency=params["frequency"],
                width=width,
                internal_phase=params["internal_phase"] + pi / 2,
            ),
        ),
        (
            "drag_gaussian",
            100e-9,
            0.2,
            {"rise": 10e-9, "beta": 0.25},
            "gaussian",
            {"fractional_breadth"},
            lambda width, amp, params: GaussianWaveformShape(fractional_breadth=1.0),
        ),
        (
            "extra_soft_square",
            100e-9,
            0.2,
            {"rise": 10e-9, "std_dev": 70e-9},
            "soft_square",
            {"fractional_top_width", "fractional_rise", "regularize"},
            lambda width, amp, params: (
                SoftSquareWaveformShape.from_extra_soft_square_waveform(
                    std_dev=params["std_dev"],
                    rise=params["rise"],
                    width=width,
                )
            ),
        ),
        (
            "gaussian_zero_edges",
            100e-9,
            0.2,
            {"rise": 10e-9, "zero_at_edges": True},
            "gaussian",
            {"fractional_breadth", "regularize"},
            lambda width, amp, params: (
                GaussianWaveformShape.from_gaussian_zero_edge_waveform(
                    std_dev=params["rise"],
                    width=width,
                    zero_at_edges=params["zero_at_edges"],
                )
            ),
        ),
        (
            "gaussian",
            100e-9,
            0.2,
            {"rise": 1 / 3},
            "gaussian",
            {"fractional_breadth", "regularize"},
            lambda width, amp, params: GaussianWaveformShape.from_gaussian_waveform(
                rise=params["rise"]
            ),
        ),
        (
            "softer_gaussian",
            100e-9,
            0.2,
            {"rise": 1 / 3},
            "gaussian",
            {"fractional_breadth", "regularize"},
            lambda width, amp, params: GaussianWaveformShape.from_softer_gaussian_waveform(
                rise=params["rise"]
            ),
        ),
        (
            "gaussian_square",
            100e-9,
            0.2,
            {"rise": 10e-9, "std_dev": 50e-9},
            "gaussian_square",
            {"fractional_rise", "fractional_top_width", "regularize"},
            lambda width, amp, params: GaussianSquareWaveformShape.from_legacy(
                std_dev=params["rise"],
                width=width,
                square_width=params["std_dev"],
            ),
        ),
        (
            "rounded_square",
            100e-9,
            0.2,
            {"rise": 5e-9, "std_dev": 50e-9},
            "rounded_square",
            {"fractional_top_width", "fractional_rise"},
            lambda width, amp, params: RoundedSquareWaveformShape.from_legacy(
                rise=params["rise"],
                std_dev=params["std_dev"],
                width=width,
            ),
        ),
        (
            "sech",
            100e-9,
            0.2,
            {"std_dev": 20e-9},
            "sech",
            {"fractional_breadth"},
            lambda width, amp, params: SechWaveformShape.from_legacy(
                std_dev=params["std_dev"],
                width=width,
            ),
        ),
        (
            "setup_hold",
            100e-9,
            0.4,
            {"rise": 10e-9, "amp_setup": 0.1},
            "setup_hold",
            {"setup", "rise_location"},
            lambda width, amp, params: SetupHoldWaveformShape.from_legacy(
                amp_setup=params["amp_setup"],
                amp=amp,
                rise=params["rise"],
                width=width,
            ),
        ),
        (
            "soft_square",
            100e-9,
            0.2,
            {"rise": 10e-9},
            "soft_square",
            {"fractional_top_width", "fractional_rise"},
            lambda width, amp, params: SoftSquareWaveformShape.from_soft_square_waveform(
                rise=params["rise"],
                width=width,
            ),
        ),
        (
            "softer_square",
            100e-9,
            0.2,
            {"rise": 10e-9, "std_dev": 60e-9},
            "soft_square",
            {"fractional_top_width", "fractional_rise", "regularize"},
            lambda width, amp, params: SoftSquareWaveformShape.from_softer_square_waveform(
                std_dev=params["std_dev"],
                rise=params["rise"],
                width=width,
            ),
        ),
        (
            "sin",
            100e-9,
            0.2,
            {"frequency": 25e6, "internal_phase": 0.1},
            "sinusoidal",
            {"internal_phase", "number_of_periods"},
            lambda width, amp, params: SinusoidalWaveformShape.from_frequency(
                frequency=params["frequency"],
                width=width,
                internal_phase=params["internal_phase"],
            ),
        ),
        (
            "square",
            100e-9,
            0.2,
            {},
            "square",
            set(),
            lambda width, amp, params: SquareWaveformShape(),
        ),
    ],
)
def test_build_shape_converts_and_matches_factory_parameterisation(
    shape,
    width,
    amp,
    extra_parameters,
    expected_shape,
    expected_parameter_names,
    factory_shape_builder,
):
    """Verify that _build_shape produces shape parameters numerically identical to those
    produced by the canonical waveform-shape factory classes in the compiler.

    This is a parity test: it guards against drift between the materialiser's parameter
    derivation and the compiler's authoritative implementations.  Any divergence here
    means the system-data materialiser would produce shapes that differ from what the
    compiler would generate for the same pulse definition.
    """
    built = _build_shape_name_and_parameters(shape, amp, width, extra_parameters)
    assert built is not None

    canonical_shape, shape_parameters = built
    assert canonical_shape == expected_shape
    assert {entry.key for entry in shape_parameters} == expected_parameter_names

    shape_from_factory = factory_shape_builder(width, amp, extra_parameters)
    actual_parameters = {entry.key: entry.value for entry in shape_parameters}

    for name, actual_value in actual_parameters.items():
        expected_value = getattr(shape_from_factory, name)
        if isinstance(expected_value, float):
            assert actual_value == pytest.approx(expected_value)
        else:
            assert actual_value == expected_value


def test_qubit_resonator_resolution_and_readout_probability_edge_paths():
    quantum_devices = _synthetic_quantum_devices()
    qubit_payload = quantum_devices["q0"]

    resolved = _resolve_resonator_payload(
        qubit_payload=qubit_payload,
        quantum_devices=quantum_devices,
    )
    assert isinstance(resolved, dict)

    missing = _resolve_resonator_payload(
        qubit_payload={"id": "qX", "measure_device": {"id": "missing"}},
        quantum_devices=quantum_devices,
    )
    assert missing is None

    assert (
        _build_readout_probability(error_mitigation=None, qubit_payload=qubit_payload)
        is None
    )
    assert (
        _build_readout_probability(
            error_mitigation={"readout_mitigation": {"linear": {"0": {"bad": 1.0}}}},
            qubit_payload=qubit_payload,
        )
        is None
    )

    prob = _build_readout_probability(
        error_mitigation={"readout_mitigation": {"linear": {0: {"0|0": 1.0, "1|0": 0.0}}}},
        qubit_payload=qubit_payload,
    )
    assert prob is not None

    assert (
        _build_qubit_modes(quantum_devices=quantum_devices, qubit_payload={"id": 1}) == ()
    )


def test_build_qubits_skips_non_mapping_and_missing_id_index_entries():
    quantum_devices = {
        "raw": "bad",
        "missing_index": {"id": "q0"},
        "missing_id": {"index": 0},
        "good": {
            "id": "q1",
            "index": 1,
            "pulse_channels": {},
        },
    }

    qubits = _build_qubits(
        quantum_devices=quantum_devices,
        error_mitigation=None,
    )
    assert len(qubits) == 1
    assert qubits[0].id == "q1"


def test_qubit_mode_and_readout_helpers_cover_remaining_skip_paths():
    quantum_devices = {
        "q0": {
            "id": "q0",
            "index": 0,
            "pulse_channels": {
                "raw": "bad",
                "drive": {"pulse_channel": {"id": "ch0", "physical_channel": {"id": "p0"}}},
            },
            "measure_device": {"id": "r0"},
        },
        "r0": {
            "id": "r0",
            "pulse_channels": {"measure": "bad"},
        },
    }

    modes = _build_qubit_modes(
        quantum_devices=quantum_devices, qubit_payload=quantum_devices["q0"]
    )
    assert len(modes) == 1

    assert (
        _build_readout_probability(
            error_mitigation={"readout_mitigation": {"linear": "bad"}},
            qubit_payload={"index": 0},
        )
        is None
    )
    assert (
        _build_readout_probability(
            error_mitigation={"readout_mitigation": {"linear": {"0": {"0|x": 1.0}}}},
            qubit_payload={"index": 0},
        )
        is None
    )
    assert (
        _build_readout_probability(
            error_mitigation={"readout_mitigation": {"linear": {"0": {"0|0": 1.0}}}},
            qubit_payload={"index": "0"},
        )
        is None
    )


def test_qubit_mode_builder_branch_matrix_for_partial_edges():
    quantum_devices = {
        "q0": {
            "id": "q0",
            "index": 0,
            "pulse_channels": {
                "cr_no_zx": {
                    "pulse_channel": {"id": "ch_cr", "physical_channel": {"id": "p0"}}
                },
                "drive_bad": {"pulse_channel": {}},
            },
            "pulse_hw_zx_pi_4": "bad",
            "measure_device": {"id": "r0", "pulse_channels": {}},
        },
        "r0": {
            "id": "r0",
            "pulse_channels": {"measure": {"pulse_channel": {}}},
        },
    }

    # pulse_channels dict true with one invalid mode and one CR mode where zx_map is not dict
    modes = _build_qubit_modes(
        quantum_devices=quantum_devices, qubit_payload=quantum_devices["q0"]
    )
    assert isinstance(modes, tuple)

    # pulse_channels not dict branch
    assert (
        _build_qubit_modes(
            quantum_devices=quantum_devices,
            qubit_payload={"id": "q1", "pulse_channels": "bad"},
        )
        == ()
    )

    # resonator_channels not dict branch
    assert (
        _build_qubit_modes(
            quantum_devices={"r0": {"id": "r0", "pulse_channels": "bad"}},
            qubit_payload={
                "id": "q2",
                "measure_device": {"id": "r0"},
                "pulse_channels": {},
            },
        )
        == ()
    )

    # weights non-list branch for acquire definition path
    defs = _build_acquire_definitions_for_mode(
        {"measure_acquire": {"delay": 1e-9, "width": 2e-9, "weights": "bad"}},
        "acquire",
    )
    assert defs is not None and defs[0].weights is None


def test_signal_path_builder_helpers_cover_fallbacks_and_skips():
    registry = ExternalResourceRegistry()
    assert (
        _register_external_resource_from_payload(
            payload={"instrument_type": "port"},
            registry=registry,
        )
        is None
    )
    assert (
        _register_external_resource_from_payload(
            payload={"instrument_type": "port"},
            registry=registry,
            fallback_id="portA",
            fallback_type="port",
        )
        == "portA"
    )

    min_blocks, max_blocks = _build_port_block_bounds(
        payload={"min_blocks": 3, "max_blocks": 5},
        sample_time=1000,
        block_size=4,
    )
    assert (min_blocks, max_blocks) == (3, 5)

    derived_min, derived_max = _build_port_block_bounds(
        payload={"pulse_duration_min": 1e-8, "pulse_duration_max": 2e-8},
        sample_time=1000,
        block_size=4,
    )
    assert derived_min >= 1
    assert derived_max >= derived_min

    oscillators = _build_oscillators({"good": {"frequency": 5e9}}, registry)
    assert len(oscillators) == 1

    with pytest.raises(TypeError):
        _build_oscillators({"bad": {"frequency": "x"}}, registry)

    quantum_devices = copy.deepcopy(_synthetic_quantum_devices())
    quantum_devices["q0"]["pulse_channels"]["dup"] = {
        "pulse_channel": {
            "id": "ch_q0_drive",
            "physical_channel": {"id": "p_q0"},
            "frequency": 5e9,
        }
    }
    quantum_devices["q0"]["pulse_channels"]["no_port"] = {
        "pulse_channel": {"id": "ch_missing"}
    }

    channels = _build_channels(
        quantum_devices=quantum_devices,
        physical_channels=_synthetic_physical_channels(),
    )
    channel_ids = {channel.id for channel in channels}
    assert "ch_q0_drive" in channel_ids
    assert "ch_missing" not in channel_ids


def test_signal_path_builders_skip_malformed_entries_and_missing_references():
    registry = ExternalResourceRegistry()

    ports = _build_ports(
        {
            "bad": "bad",
            "no_sample_time": {"id": "no_sample_time"},
            "good": {"id": "good", "sample_time": 1e-9},
        },
        registry,
    )
    assert len(ports) == 1
    assert ports[0].id == "good"

    oscillators = _build_oscillators(
        {
            "bad_payload": "bad",
            "missing_freq": {},
            "good": {"frequency": 5e9},
        },
        registry,
    )
    assert len(oscillators) == 1

    quantum_devices = {
        "raw": "bad",
        "no_pulses": {"pulse_channels": "bad"},
        "q0": {
            "id": "q0",
            "pulse_channels": {
                "raw_view": "bad",
                "no_pulse_channel": {},
                "bad_pulse_channel": {"pulse_channel": "bad"},
                "bad_port": {
                    "pulse_channel": {
                        "id": "ch_bad_port",
                        "physical_channel": {"id": 1},
                        "frequency": 5e9,
                    }
                },
                "missing_top": {
                    "pulse_channel": {
                        "id": "ch_missing_top",
                        "physical_channel": {"id": "missing"},
                        "frequency": 5e9,
                    }
                },
                "good": {
                    "pulse_channel": {
                        "id": "ch_good",
                        "physical_channel": {"id": "p0"},
                        "frequency": 5e9,
                    }
                },
            },
        },
    }
    physical_channels = {"p0": {"id": "p0", "baseband": "bad"}, "missing": "bad"}

    channels = _build_channels(
        quantum_devices=quantum_devices,
        physical_channels=physical_channels,
    )
    assert [channel.id for channel in channels] == ["ch_missing_top", "ch_good"]
    assert all(channel.oscillator_reference is None for channel in channels)


def _cross_resonance_devices() -> dict:
    """Q0 drives q1.

    Each direction has its own ZX calibration, so a test can tell them apart.
    """
    return {
        "q0": {
            "id": "q0",
            "index": 0,
            "pulse_channels": {
                "drive": {"pulse_channel": {"id": "q0.drive"}},
                "q1.cross_resonance": {"pulse_channel": {"id": "q0.q1.cross_resonance"}},
            },
            "pulse_hw_zx_pi_4": {
                "q1": {"shape": "square", "width": 10e-9, "amp": 0.2, "phase": 0.5}
            },
        },
        "q1": {
            "id": "q1",
            "index": 1,
            "pulse_channels": {
                "drive": {"pulse_channel": {"id": "q1.drive"}},
                "q0.cross_resonance_cancellation": {
                    "pulse_channel": {"id": "q0.q1.cross_resonance_cancellation"}
                },
            },
            "pulse_hw_zx_pi_4": {"q0": {"shape": "square", "width": 30e-9, "amp": 0.9}},
        },
    }


def _modes_by_id(devices: dict, qubit_id: str) -> dict:
    modes = _build_qubit_modes(quantum_devices=devices, qubit_payload=devices[qubit_id])
    return {mode.id: mode for mode in modes}


def test_cross_resonance_mode_is_owned_by_target():
    """In the CR model the target owns the frames of the coupling: q0's CR channel to q1
    becomes q1's mode ``q0.cross_resonance``, with the same channel id."""
    devices = _cross_resonance_devices()
    q0_modes = _modes_by_id(devices, "q0")
    q1_modes = _modes_by_id(devices, "q1")

    assert not any("cross_resonance" in mode_id for mode_id in q0_modes)
    assert q1_modes["q0.cross_resonance"].channel_id == "q0.q1.cross_resonance"
    assert (
        q1_modes["q0.cross_resonance_cancellation"].channel_id
        == "q0.q1.cross_resonance_cancellation"
    )


@pytest.mark.parametrize(
    "mode_id", ["q0.cross_resonance", "q0.cross_resonance_cancellation"]
)
def test_cr_and_crc_waveforms_use_control_calibration(mode_id):
    """Both tones use the control's ZX calibration toward the target, not the target's
    calibration in the other direction."""
    mode = _modes_by_id(_cross_resonance_devices(), "q1")[mode_id]
    waveforms = {waveform.id: waveform for waveform in mode.waveform_definitions}

    assert waveforms["zx_pi_4"].width == 10_000
    assert waveforms["zx_pi_4"].amp == 0.2


def test_cross_resonance_modes_without_zx_calibration_have_no_waveforms():
    """A coupling with no ZX calibration still gives the target both modes."""
    devices = _cross_resonance_devices()
    del devices["q0"]["pulse_hw_zx_pi_4"]
    q1_modes = _modes_by_id(devices, "q1")

    assert q1_modes["q0.cross_resonance"].waveform_definitions == ()
    assert q1_modes["q0.cross_resonance_cancellation"].waveform_definitions == ()


def _couple(devices: dict, control: str, target: str, amp: float) -> None:
    """Add a ``control`` → ``target`` coupling, with the ZX amplitude ``amp``."""
    devices[control]["pulse_channels"][f"{target}.cross_resonance"] = {
        "pulse_channel": {"id": f"{control}.{target}.cross_resonance"}
    }
    devices[control].setdefault("pulse_hw_zx_pi_4", {})[target] = {
        "shape": "square",
        "width": 10e-9,
        "amp": amp,
    }
    devices[target]["pulse_channels"][f"{control}.cross_resonance_cancellation"] = {
        "pulse_channel": {"id": f"{control}.{target}.cross_resonance_cancellation"}
    }


def _coupling_modes(devices: dict, qubit_id: str) -> dict:
    return {
        mode_id: mode
        for mode_id, mode in _modes_by_id(devices, qubit_id).items()
        if "cross_resonance" in mode_id
    }


def test_coupling_both_ways_gives_each_qubit_its_incoming_modes():
    """Each qubit owns the modes of the coupling it is the target of, and each PuRR channel
    is used by exactly one qubit."""
    devices = _cross_resonance_devices()
    _couple(devices, "q1", "q0", amp=0.4)
    q0_modes = _coupling_modes(devices, "q0")
    q1_modes = _coupling_modes(devices, "q1")

    assert set(q0_modes) == {"q1.cross_resonance", "q1.cross_resonance_cancellation"}
    assert set(q1_modes) == {"q0.cross_resonance", "q0.cross_resonance_cancellation"}
    channels = [mode.channel_id for mode in (*q0_modes.values(), *q1_modes.values())]
    assert len(channels) == len(set(channels)) == 4


def test_target_with_two_controls_takes_each_controls_calibration():
    """A target with two controls owns two pairs of modes, each with its own control's ZX
    calibration."""
    devices = {
        **_cross_resonance_devices(),
        "q2": {"id": "q2", "index": 2, "pulse_channels": {}},
    }
    _couple(devices, "q0", "q2", amp=0.3)
    _couple(devices, "q1", "q2", amp=0.7)
    q2_modes = _coupling_modes(devices, "q2")

    assert len(q2_modes) == 4
    for control, amp in (("q0", 0.3), ("q1", 0.7)):
        for suffix in ("cross_resonance", "cross_resonance_cancellation"):
            (waveform,) = q2_modes[f"{control}.{suffix}"].waveform_definitions
            assert waveform.amp == amp


def test_cross_resonance_channel_without_cancellation_gives_no_modes():
    """The target's cancellation channels name its controls, so a control's CR channel with
    no cancellation channel on the target gives the target no coupling modes."""
    devices = _cross_resonance_devices()
    del devices["q1"]["pulse_channels"]["q0.cross_resonance_cancellation"]
    assert _coupling_modes(devices, "q1") == {}


@pytest.mark.parametrize("control_payload", [None, {"id": "q0"}])
def test_control_without_channels_gives_only_the_cancellation_mode(control_payload):
    """A control missing from the devices, or with no pulse channels, has no CR channel to
    give, so the target keeps only its cancellation mode, with no waveforms."""
    devices = _cross_resonance_devices()
    if control_payload is None:
        del devices["q0"]
    else:
        devices["q0"] = control_payload
    modes = _coupling_modes(devices, "q1")
    assert set(modes) == {"q0.cross_resonance_cancellation"}
    assert modes["q0.cross_resonance_cancellation"].waveform_definitions == ()


def test_incoming_cross_resonance_view_without_channel_is_skipped():
    """A control's CR view with no pulse channel gives the target no CR mode."""
    devices = _cross_resonance_devices()
    devices["q0"]["pulse_channels"]["q1.cross_resonance"] = {"pulse_channel": {}}
    assert "q0.cross_resonance" not in _modes_by_id(devices, "q1")


def test_purr_model_target_tones_use_their_own_channels():
    """From a PuRR model, the target's CR mode is the control's CR channel and its
    cancellation mode is PuRR's cancellation channel on the target, each with its own port
    and scale."""
    hw = get_default_echo_hardware(2, connectivity=[(0, 1)])
    control, target = hw.get_qubit(0), hw.get_qubit(1)
    cr = control.get_pulse_channel(ChannelType.cross_resonance, [target])
    crc = target.get_pulse_channel(ChannelType.cross_resonance_cancellation, [control])
    cr.scale, crc.scale = 0.25, 0.75

    data = materialise(source_payload=json.loads(hw.get_calibration()))

    channels = {channel.id: channel for channel in data.channels}
    q1_modes = {
        mode.id: mode for mode in next(q for q in data.qubits if q.id == "Q1").modes
    }
    tones = {
        mode_id: channels[q1_modes[mode_id].channel_id]
        for mode_id in ("Q0.cross_resonance", "Q0.cross_resonance_cancellation")
    }
    assert {mode_id: (c.port_id, c.scale) for mode_id, c in tones.items()} == {
        "Q0.cross_resonance": (cr.physical_channel.full_id(), 0.25),
        "Q0.cross_resonance_cancellation": (crc.physical_channel.full_id(), 0.75),
    }


def _x_references(payload: dict) -> set[str]:
    x = next(op for op in _build_operations(payload) if op.id == "x")
    return {
        step.operation_id
        for variant in x.variants
        for step in variant.operation_steps
        if isinstance(step, OperationReferenceStepData)
    }


@pytest.mark.parametrize(
    "has_waveform, direct_x_pi, plays_x_pi",
    [(True, None, False), (True, False, False), (True, True, True), (False, True, False)],
)
def test_x_plays_x_pi_only_when_calibrated_and_direct_x_pi_is_set(
    has_waveform, direct_x_pi, plays_x_pi
):
    """As in the legacy builders, X plays one ``x_pi`` pulse only when the qubit has a
    calibrated X(π) pulse and its ``direct_x_pi`` flag is set; otherwise ``x`` calls ``sx``
    twice and no ``x_pi`` operation is built."""
    payload = {
        "id": "q0",
        "pulse_channels": {"drive": {"pulse_channel": {"id": "ch_q0_drive"}}},
        "pulse_hw_x_pi_2": {"shape": "square", "width": 20e-9, "amp": 0.2},
    }
    if has_waveform:
        payload["pulse_hw_x_pi"] = {"shape": "square", "width": 40e-9, "amp": 0.4}
    if direct_x_pi is not None:
        payload["direct_x_pi"] = direct_x_pi
    assert ("x_pi" in _x_references(payload)) is plays_x_pi
    operation_ids = {operation.id for operation in _build_operations(payload)}
    assert ("x_pi" in operation_ids) is plays_x_pi


def test_purr_model_direct_x_pi_reaches_x_and_ecr():
    """From a PuRR model, a qubit with ``direct_x_pi`` set plays ``x_pi`` in ``x`` and in
    its ECR; a qubit without it calls sx twice in ``x`` and has no ``x_pi``."""
    hw = get_default_echo_hardware(2, connectivity=[(0, 1)])
    hw.get_qubit(0).direct_x_pi = True

    data = materialise(source_payload=json.loads(hw.get_calibration()))

    def steps(qubit_id: str, operation_id: str) -> list[str]:
        qubit = next(q for q in data.qubits if q.id == qubit_id)
        (variant,) = next(o for o in qubit.operations if o.id == operation_id).variants
        return [
            step.operation_id
            for step in variant.operation_steps
            if isinstance(step, OperationReferenceStepData)
        ]

    q1_operation_ids = {
        o.id for o in next(q for q in data.qubits if q.id == "Q1").operations
    }
    assert steps("Q0", "x") == ["x_pi"]
    assert steps("Q0", "ecr_Q1") == ["zx_Q1", "x_pi", "zx_Q1"]
    assert steps("Q1", "x") == ["sx", "sx"]
    assert "x_pi" not in q1_operation_ids
