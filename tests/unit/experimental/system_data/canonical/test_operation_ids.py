# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
import pytest

from qat.experimental.dialect.gate.ir import CXOp, CZOp, get_operation_name
from qat.experimental.system_data.canonical.operation_ids import (
    OperationId,
    split_operation_id,
)
from qat.experimental.system_data.materialisers.operations.defaults import (
    make_ccnot_operation,
    make_cswap_operation,
    make_default_operations,
)

_QUBITS = frozenset({"q0", "q1", "q2", "Q4"})


@pytest.mark.parametrize(
    "operation_id, expected",
    [
        ("x", ("x", ())),
        ("x_pi_2", ("x_pi_2", ())),
        ("passive_reset", ("passive_reset", ())),
        ("cnot_q1", ("cnot", ("q1",))),
        ("cz_Q4", ("cz", ("Q4",))),
        ("zx_pi_4_tones_q1", ("zx_pi_4_tones", ("q1",))),
        ("ccnot_q1_q2", ("ccnot", ("q1", "q2"))),
    ],
)
def test_splits_the_qubits_off_the_end(operation_id, expected):
    assert split_operation_id(operation_id, _QUBITS) == expected


def test_result_names_its_parts():
    result = split_operation_id("cnot_q1", _QUBITS)
    assert result == OperationId(name="cnot", qubit_ids=("q1",))
    assert result.name == "cnot"
    assert result.qubit_ids == ("q1",)


@pytest.mark.parametrize("operation_id", ["cnot_q9", "cnot_", "q1"])
def test_part_that_is_not_a_qubit_stays_in_the_name(operation_id):
    """Only a qubit the device has is split off, and a name is never empty."""
    assert split_operation_id(operation_id, _QUBITS) == (operation_id, ())


@pytest.mark.parametrize(
    "operation_id, qubit_ids, expected",
    [
        ("ecr_q_target", {"q0", "q_target"}, ("ecr", ("q_target",))),
        ("ecr_q_target", {"target", "q_target"}, ("ecr", ("q_target",))),
        ("ccnot_q_a_q_b", {"q_a", "q_b"}, ("ccnot", ("q_a", "q_b"))),
        ("_q1", {"q1"}, ("_q1", ())),
    ],
)
def test_qubit_id_with_an_underscore_is_split_off_whole(operation_id, qubit_ids, expected):
    """The longest qubit id that ends the id is taken, and a name is never empty."""
    assert split_operation_id(operation_id, qubit_ids) == expected


@pytest.mark.parametrize(
    "operation, expected",
    [
        (make_ccnot_operation("q1", "q2"), ("ccnot", ("q1", "q2"))),
        (make_cswap_operation("q1", "q2"), ("cswap", ("q1", "q2"))),
    ],
)
def test_multi_qubit_default_ids_list_their_other_qubits(operation, expected):
    assert split_operation_id(operation.id, _QUBITS) == expected


def test_every_single_qubit_default_lists_no_qubit():
    """Only the multi-qubit defaults list a qubit after their name."""
    operations = make_default_operations(
        qubit_id="q0", coupled_qubit_ids=("q1",), control_qubit_ids=("q1",)
    )
    listing = {op.id for op in operations if split_operation_id(op.id, _QUBITS).qubit_ids}
    assert listing == {"cnot_q1", "cz_q1", "ecr_q1", "zx_q1", "zx_pi_4_tones_q1"}


@pytest.mark.parametrize(
    "operation_id, expected",
    [(OperationId("cnot", ("q2",)), "cnot_q2"), (OperationId("x_pi_2", ()), "x_pi_2")],
)
def test_id_joins_the_name_and_qubits(operation_id, expected):
    assert operation_id.id == expected


@pytest.mark.parametrize(
    "operation_id", ["x", "x_pi_2", "cnot_q1", "cz_Q4", "zx_pi_4_tones_q1", "ccnot_q1_q2"]
)
def test_id_reverses_split(operation_id):
    assert split_operation_id(operation_id, _QUBITS).id == operation_id


@pytest.mark.parametrize("op_type, expected", [(CXOp, "cnot_Q2"), (CZOp, "cz_Q2")])
def test_gate_op_on_two_qubits_names_the_partner(op_type, expected):
    """A gate op from Q1 to Q2 is the operation Q1 stores with Q2 as its suffix."""
    assert OperationId(get_operation_name(op_type), ("Q2",)).id == expected
