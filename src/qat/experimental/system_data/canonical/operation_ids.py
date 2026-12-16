# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Read an operation's name and the qubits it acts on from its id.

An operation acts on its owner and on the qubits its id lists at the end, each after an
underscore: ``"cnot_q1"`` owned by ``q0`` is ``cnot`` on ``q0`` then ``q1``. The owner is
always the first qubit, and the others follow in the order the id lists them.

The id is read against the device's qubit ids, so no table of operation names is needed: a
trailing part is a qubit only if the device has a qubit with that id. A qubit id may hold
underscores, so ``"ecr_q_target"`` lists ``q_target``. Where more than one qubit id ends the
id, the longest is taken.
"""

from collections.abc import Collection
from typing import NamedTuple


class OperationId(NamedTuple):
    """An operation id split into its name and the qubits it lists.

    :ivar name: The operation's name, such as ``"cnot"``.
    :ivar qubit_ids: The ids of the qubits listed after the name, in order. The owner is
        not among them.
    """

    name: str
    qubit_ids: tuple[str, ...]

    @property
    def id(self) -> str:
        """The operation id its owner stores: the name, then each listed qubit's id.

        On a result of :func:`split_operation_id`, it rebuilds the id that was split. The
        reverse need not hold: with qubits ``q1`` and ``gate_q1``,
        ``OperationId("custom_gate", ("q1",)).id`` is ``"custom_gate_q1"``, which splits as
        ``custom`` on ``gate_q1``. With
        :func:`~qat.experimental.dialect.gate.ir.get_operation_name`, it gives the id for a
        gate op on given qubits: a ``gate.op.cx`` from ``q1`` to ``q2`` is ``cnot_q2`` on
        ``q1``.

        >>> OperationId("cnot", ("q2",)).id
        'cnot_q2'
        >>> OperationId("x_pi_2", ()).id
        'x_pi_2'
        """
        return "_".join((self.name, *self.qubit_ids))


def split_operation_id(operation_id: str, qubit_ids: Collection[str]) -> OperationId:
    """Return an operation's name and the qubits its id lists after it.

    .. code-block:: python

        split_operation_id("cnot_q1", {"q0", "q1"})  # OperationId("cnot", ("q1",))
        split_operation_id("x_pi_2", {"q0", "q1"})  # OperationId("x_pi_2", ())
        split_operation_id("cnot_q9", {"q0", "q1"})  # OperationId("cnot_q9", ())
        split_operation_id("ecr_q_t", {"t", "q_t"})  # OperationId("ecr", ("q_t",))

    :param operation_id: The operation's id.
    :param qubit_ids: The ids of the device's qubits.
    :returns: The name, and the ids of the qubits listed after it, in order.
    """
    name = operation_id
    listed: list[str] = []
    while qubit_id := _last_qubit_id(name, qubit_ids):
        listed.append(qubit_id)
        name = name[: -len(qubit_id) - 1]
    return OperationId(name=name, qubit_ids=tuple(reversed(listed)))


def _last_qubit_id(name: str, qubit_ids: Collection[str]) -> str | None:
    """Return the longest qubit id ending ``name`` after an underscore, leaving a name."""
    return max(
        (
            qubit_id
            for qubit_id in qubit_ids
            if len(name) > len(qubit_id) + 1 and name.endswith(f"_{qubit_id}")
        ),
        key=len,
        default=None,
    )
