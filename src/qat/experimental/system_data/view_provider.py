# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Build and share derived views for a fixed set of system data."""

from __future__ import annotations

from collections.abc import Hashable
from threading import RLock
from typing import TypeVar, cast

from qat.experimental.system_data.canonical.schema import CanonicalSystemData

_View = TypeVar("_View")
_ViewKey = tuple[type, tuple[tuple[str, Hashable], ...]]


class ViewCycleError(RuntimeError):
    """A derivation requested the same view and parameters before its build finished."""


class ViewProvider:
    """Build views on demand from one immutable set of canonical system data.

    A compile pipeline creates one provider when it is built. Its components share the
    cached views across compile invocations. Rebuilding the pipeline creates a fresh
    provider, even if the canonical data is unchanged.

    :param system_data: Canonical data for the pipeline.
    :raises TypeError: If the input is not canonical system data.
    """

    def __init__(self, system_data: CanonicalSystemData) -> None:
        if not isinstance(system_data, CanonicalSystemData):
            raise TypeError(
                f"Expected CanonicalSystemData, got {type(system_data).__name__}"
            )
        self._system_data = system_data
        self._cache: dict[_ViewKey, object] = {}
        self._views_in_progress: set[_ViewKey] = set()
        self._lock = RLock()

    @classmethod
    def of(cls, data: CanonicalSystemData | ViewProvider) -> ViewProvider:
        """Return an existing provider or create one from canonical data.

        :param data: Canonical data or a provider.
        :returns: The provider for that data.
        """
        return data if isinstance(data, ViewProvider) else cls(data)

    @property
    def system_data(self) -> CanonicalSystemData:
        """Return the canonical data this provider was built with.

        :returns: The canonical system data.
        """
        return self._system_data

    def get(self, view_type: type[_View], **params: Hashable) -> _View:
        """Return the same view for each request with the same type and parameters.

        A view can define ``derive_from_provider(views, **params)`` to request dependencies
        through this provider. Otherwise, ``derive(system_data, **params)`` is used.
        Recursive requests for the same view and parameters raise an error; concurrent
        requests from other threads wait for the build. Failed derivations are not cached.

        :param view_type: A class with a derivation method.
        :param params: Hashable keyword arguments for derivation.
        :returns: The derived view.
        :raises TypeError: If the class cannot be derived or a parameter is unhashable.
        :raises ViewCycleError: If a derivation requests a view already being built.
        """
        view_key = (view_type, tuple(sorted(params.items())))
        with self._lock:
            if view_key not in self._cache:
                if view_key in self._views_in_progress:
                    raise ViewCycleError(f"Cyclic derivation of {view_type.__name__}")
                self._views_in_progress.add(view_key)
                try:
                    self._cache[view_key] = self._derive(view_type, **params)
                finally:
                    self._views_in_progress.remove(view_key)
            return cast(_View, self._cache[view_key])

    def _derive(self, view_type: type[_View], **params: Hashable) -> _View:
        derive_from_provider = getattr(view_type, "derive_from_provider", None)
        if callable(derive_from_provider):
            return derive_from_provider(self, **params)
        derive = getattr(view_type, "derive", None)
        if not callable(derive):
            raise TypeError(f"{view_type.__name__} does not define a derivation method")
        return derive(self.system_data, **params)
