# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Load canonical system data from a calibration file."""

import json
from pathlib import Path

from qat.experimental.system_data.canonical.schema import CanonicalSystemData
from qat.experimental.system_data.materialisers.boundary import materialise
from qat.experimental.system_data.materialisers.errors import (
    MaterialisationError,
    SourceValidationError,
)


class CanonicalSystemDataLoader:
    """Read a calibration file, such as a PuRR JSON dump, on each load.

    :param path: Path to the UTF-8 JSON calibration file.
    """

    def __init__(self, path: Path | str):
        self._path = Path(path)

    def load(self) -> CanonicalSystemData:
        """Return validated canonical system data without building derived views.

        :returns: Canonical system data for this calibration.
        :raises OSError: If the calibration file cannot be read.
        :raises SourceValidationError: If the file is not a UTF-8 JSON object.
        :raises MaterialisationError: If materialisation fails. Preserves the boundary error
            type and diagnostics and adds the file path.
        """
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SourceValidationError(
                f"Invalid JSON in calibration file '{self._path}': {exc}",
                path=str(self._path),
            ) from exc

        if not isinstance(payload, dict):
            raise SourceValidationError(
                f"Calibration file '{self._path}' must contain a JSON object.",
                path=str(self._path),
            )

        try:
            return materialise(source_payload=payload)
        except MaterialisationError as exc:
            raise type(exc)(
                f"Cannot materialise calibration file '{self._path}': {exc}",
                source_type=exc.source_type,
                source_version=exc.source_version,
                path=exc.path,
                details={**exc.details, "file": str(self._path)},
            ) from exc
