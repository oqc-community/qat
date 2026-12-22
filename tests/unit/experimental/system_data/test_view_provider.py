# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Barrier, Event

import pytest

from qat.experimental.system_data.canonical.schema import (
    CanonicalSystemData,
    QubitCouplingData,
    QubitData,
    TwoQubitGateFidelityData,
)
from qat.experimental.system_data.circuit.qubits import QubitView
from qat.experimental.system_data.circuit.topology import ScipyTopologyView, TopologyView
from qat.experimental.system_data.view_provider import ViewCycleError, ViewProvider


def test_view_is_derived_once_on_first_request(mocker):
    data = CanonicalSystemData()
    derive = mocker.spy(QubitView, "derive")
    views = ViewProvider(data)

    derive.assert_not_called()
    view = views.get(QubitView)
    assert views.get(QubitView) is view
    derive.assert_called_once_with(data)


def test_nested_view_uses_the_cached_parent(mocker):
    data = CanonicalSystemData(
        qubits=(QubitData(id="q0", index=0), QubitData(id="q1", index=1)),
        couplings=(
            QubitCouplingData(
                source_qubit_id="q0",
                target_qubit_id="q1",
                gate_fidelities=(TwoQubitGateFidelityData(gate="cx", fidelity=0.97),),
            ),
        ),
    )
    derive_qubits = mocker.spy(QubitView, "derive")
    derive_topology = mocker.spy(TopologyView, "derive")
    views = ViewProvider(data)

    scipy_topology = views.get(ScipyTopologyView)
    topology = views.get(TopologyView)
    qubits = views.get(QubitView)
    assert scipy_topology.adjacency_matrix[0, 1]
    assert topology.are_coupled("q0", "q1")
    assert tuple(qubits.qubits) == ("q0", "q1")
    derive_topology.assert_called_once_with(qubits)
    derive_qubits.assert_called_once_with(data)


def test_new_view_types_can_request_their_own_dependencies():
    @dataclass(frozen=True)
    class Parent:
        qubits: QubitView

        @classmethod
        def derive_from_provider(cls, views: ViewProvider):
            return cls(views.get(QubitView))

    @dataclass(frozen=True)
    class Child:
        parent: Parent

        @classmethod
        def derive_from_provider(cls, views: ViewProvider):
            return cls(views.get(Parent))

    views = ViewProvider(CanonicalSystemData())
    child = views.get(Child)
    assert child.parent is views.get(Parent)
    assert child.parent.qubits is views.get(QubitView)


def test_provider_requires_canonical_system_data():
    qubits = QubitView.derive(CanonicalSystemData())

    with pytest.raises(TypeError, match="CanonicalSystemData"):
        ViewProvider(qubits)


def test_get_rejects_unsupported_view_types():
    views = ViewProvider(CanonicalSystemData())

    with pytest.raises(TypeError, match="object"):
        views.get(object)


def test_get_rejects_unhashable_parameters():
    views = ViewProvider(CanonicalSystemData())

    with pytest.raises(TypeError, match="unhashable"):
        views.get(QubitView, qubit_ids={"q0"})


def test_concurrent_requests_get_the_same_view(mocker):
    data = CanonicalSystemData()
    views = ViewProvider(data)
    original_derive = QubitView.derive
    requests_ready = Barrier(2, timeout=5)
    allow_derivation = Event()
    started_derivation = Event()

    def derive(parent: CanonicalSystemData) -> QubitView:
        started_derivation.set()
        assert allow_derivation.wait(timeout=5)
        return original_derive(parent)

    build = mocker.patch.object(QubitView, "derive", side_effect=derive)

    def get_view() -> QubitView:
        requests_ready.wait()
        return views.get(QubitView)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(get_view)
        second = executor.submit(get_view)
        try:
            assert started_derivation.wait(timeout=5)
        finally:
            allow_derivation.set()
        assert first.result(timeout=5) is second.result(timeout=5)
    build.assert_called_once_with(data)


def test_new_provider_derives_its_own_view(mocker):
    data = CanonicalSystemData()
    derive = mocker.spy(QubitView, "derive")

    assert ViewProvider(data).get(QubitView) is not ViewProvider(data).get(QubitView)
    assert derive.call_count == 2


def test_cache_key_ignores_keyword_order_but_distinguishes_values():
    class View:
        @classmethod
        def derive(cls, parent: CanonicalSystemData, *, first: int, second: int):
            return cls()

    views = ViewProvider(CanonicalSystemData())
    view = views.get(View, first=1, second=2)
    assert views.get(View, second=2, first=1) is view
    assert views.get(View, first=2, second=1) is not view


def test_cyclic_derivation_does_not_poison_cache(monkeypatch):
    views = ViewProvider(CanonicalSystemData())

    with monkeypatch.context() as scoped:
        scoped.setattr(QubitView, "derive", lambda _: views.get(QubitView))
        with pytest.raises(ViewCycleError, match="QubitView"):
            views.get(QubitView)

    assert isinstance(views.get(QubitView), QubitView)
