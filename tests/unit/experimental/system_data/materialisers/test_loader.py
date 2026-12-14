# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
import re

import pytest

from qat.core.config.descriptions import CanonicalSystemDataLoaderDescription
from qat.experimental.system_data.canonical.schema import CanonicalSystemData
from qat.experimental.system_data.materialisers.errors import (
    SourceValidationError,
    UnsupportedSourceError,
)
from qat.experimental.system_data.materialisers.loader import CanonicalSystemDataLoader


def test_configured_loader_materialises_purr_calibration(testpath):
    path = testpath / "files" / "calibrations" / "qblox_calibration.json"
    description = CanonicalSystemDataLoaderDescription.model_validate(
        {"name": "genesis", "path": str(path)}
    )

    result = description.construct().load()

    assert isinstance(result, CanonicalSystemData)
    assert result.qubits
    assert result.channels


def test_missing_calibration_names_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError, match=re.escape(str(path))):
        CanonicalSystemDataLoader(path).load()


@pytest.mark.parametrize("content", [b"{", b"[]", b"\xff"])
def test_invalid_json_calibration_names_file(tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_bytes(content)

    with pytest.raises(SourceValidationError, match=re.escape(str(path))):
        CanonicalSystemDataLoader(path).load()


def test_unsupported_calibration_preserves_boundary_error(tmp_path):
    path = tmp_path / "unsupported.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(UnsupportedSourceError, match=re.escape(str(path))) as error:
        CanonicalSystemDataLoader(path).load()

    assert error.value.source_type == "unknown"
    assert error.value.details["file"] == str(path)
    assert error.value.details["supported_sources"]


def test_invalid_purr_calibration_preserves_json_path(tmp_path):
    path = tmp_path / "invalid-purr.json"
    path.write_text(
        '{"metadata": {"source_type": "purr", "source_version": "0.1.0"}}',
        encoding="utf-8",
    )

    with pytest.raises(SourceValidationError, match=re.escape(str(path))) as error:
        CanonicalSystemDataLoader(path).load()

    assert error.value.path == "$"
    assert error.value.details["file"] == str(path)
    assert "quantum_devices" in error.value.details["missing_keys"]
