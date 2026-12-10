# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

import pytest

from qat.experimental.system_data.materialisers.errors import SourceValidationError
from qat.experimental.system_data.materialisers.purr.adapter import (
    _drop_cr_crc_channels_to_absent_qubits,
    _normalise_crc_channel_ids,
    _normalise_default_acquire_mode,
)
from qat.experimental.system_data.materialisers.purr.materialise import (
    _detect_supported_reset_methods,
)


@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"default_acquire_mode": []}, None),
        ({"default_acquire_mode": ["integrator"]}, "integrator"),
        ({"default_acquire_mode": "raw"}, "raw"),
    ],
)
def test_normalise_default_acquire_mode_coerces_legacy_shapes(payload, expected):
    """Legacy default-acquire-mode forms should normalize to string-or-none."""

    _normalise_default_acquire_mode(payload)
    assert payload["default_acquire_mode"] == expected


def test_normalise_default_acquire_mode_rejects_invalid_list_shape():
    """Non-string list entries should fail fast at adapter normalisation stage."""

    payload = {"default_acquire_mode": [1]}

    with pytest.raises(SourceValidationError, match="Unsupported default_acquire_mode"):
        _normalise_default_acquire_mode(payload)


def test_normalise_default_acquire_mode_rejects_non_list_non_str():
    """Non-list, non-str, non-None value raises SourceValidationError."""
    payload = {"default_acquire_mode": 42}
    with pytest.raises(SourceValidationError, match="Unsupported default_acquire_mode"):
        _normalise_default_acquire_mode(payload)


@pytest.mark.parametrize("payload", [{}, {"quantum_devices": "bad"}])
def test_normalise_crc_channel_ids_ignores_missing_quantum_devices(payload):
    """Without a quantum-devices mapping there is nothing to rewrite."""
    _normalise_crc_channel_ids(payload)
    assert payload in ({}, {"quantum_devices": "bad"})


def test_normalise_crc_channel_ids_leaves_malformed_shapes_for_validators():
    """Entries it cannot parse are left as they are; a parseable id naming another pair is
    removed."""
    untouched = {
        42: {"pulse_channel": {}},
        "Q2.cross_resonance_cancellation": "not_a_dict",
        "Q4.cross_resonance_cancellation": {"pulse_channel": "bad"},
        "Q5.cross_resonance_cancellation": {"pulse_channel": {"id": 999}},
        "Q6.cross_resonance_cancellation": {
            "pulse_channel": {"id": "Q0.cross_resonance_cancellation"}
        },
        "Q7.cross_resonance_cancellation": {
            "pulse_channel": {"id": "Q0.Q7.cross_resonance"}
        },
    }
    payload = {
        "quantum_devices": {
            "bad_device": "not_a_dict",
            "Q8": {"pulse_channels": "bad"},
            "Q0": {
                "pulse_channels": {
                    **untouched,
                    "Q1.cross_resonance_cancellation": {
                        "pulse_channel": {"id": "Q2.Q3.cross_resonance_cancellation"}
                    },
                }
            },
        }
    }

    _normalise_crc_channel_ids(payload)

    assert payload["quantum_devices"]["Q0"]["pulse_channels"] == untouched
    assert payload["quantum_devices"]["Q8"] == {"pulse_channels": "bad"}


@pytest.mark.parametrize("payload", [{}, {"quantum_devices": "bad"}])
def test_drop_cr_crc_channels_to_absent_qubits_ignores_missing_quantum_devices(payload):
    """Without a quantum-devices mapping there is nothing to remove."""
    _drop_cr_crc_channels_to_absent_qubits(payload)
    assert payload in ({}, {"quantum_devices": "bad"})


def test_drop_cr_crc_channels_to_absent_qubits(caplog):
    """Channels to a qubit the device lacks are removed, with a warning naming them; every
    other channel stays."""
    kept = {
        "Q1.cross_resonance": {"pulse_channel": {"id": "Q0.Q1.cross_resonance"}},
        "Q1.cross_resonance_cancellation": {
            "pulse_channel": {"id": "Q0.Q1.cross_resonance_cancellation"}
        },
        "drive": {"pulse_channel": {"id": "Q0.drive"}},
        "Q9.drive": {"pulse_channel": {"id": "Q0.Q9.drive"}},
        42: {"pulse_channel": {}},
    }
    payload = {
        "quantum_devices": {
            "bad_device": "not_a_dict",
            "Q8": {"pulse_channels": "bad"},
            "Q1": {"pulse_channels": {}},
            "Q0": {
                "pulse_channels": {
                    **kept,
                    "Q9.cross_resonance": {
                        "pulse_channel": {"id": "Q0.Q9.cross_resonance"}
                    },
                    "Q9.cross_resonance_cancellation": "not_a_dict",
                }
            },
        }
    }

    with caplog.at_level("WARNING"):
        _drop_cr_crc_channels_to_absent_qubits(payload)

    assert payload["quantum_devices"]["Q0"]["pulse_channels"] == kept
    assert payload["quantum_devices"]["Q8"] == {"pulse_channels": "bad"}
    assert (
        "Dropping pulse channels on 'Q0' to qubits not in the calibration: "
        "Q9.cross_resonance, Q9.cross_resonance_cancellation." in caplog.text
    )
    assert "'Q1'" not in caplog.text


def test_detect_supported_reset_methods_uses_structural_qubit_classification():
    """Reset detection should use qubit structure, not ID naming conventions."""

    payload = {
        "quantum_devices": {
            # Resonator-like record with reset key should be ignored.
            "resonator_like": {
                "id": "R1",
                "pulse_channels": {"reset": {}},
            },
            # Qubit by index; should contribute ddrop.
            "qubit_by_index": {
                "id": "device_a",
                "index": 3,
                "pulse_channels": {
                    "reset": {},
                },
            },
            # Qubit by measure_device fallback; no built-in reset method.
            "qubit_by_measure_device": {
                "id": "device_b",
                "measure_device": {"id": "R2"},
            },
        }
    }

    supported = _detect_supported_reset_methods(payload)

    assert supported == ["ddrop"]
