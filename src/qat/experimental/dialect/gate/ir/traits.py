# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

from dataclasses import dataclass

from xdsl.ir import Operation
from xdsl.traits import OpTrait


class CliffordTrait(OpTrait):
    """A trait that signifies every instance of the operation is a Clifford gate.

    Passes use it to ask whether a gate is Clifford without listing gates.
    """

    ...


@dataclass(frozen=True)
class OperationNameTrait(OpTrait):
    """Names the system-data operation that implements every instance of the operation.

    The name has no qubit suffix: ``gate.op.cx`` is implemented by ``cnot``, which the
    control qubit stores as ``cnot_<target>``. Read it with :func:`get_operation_name`.
    An op without this trait has no operation of its own, such as a barrier.

    :ivar name: The operation's name, for example ``"cnot"``.
    """

    name: str


def get_operation_name(op: Operation | type[Operation]) -> str | None:
    """Return the name of the system-data operation that implements an op.

    .. code-block:: python

        get_operation_name(CXOp)  # "cnot"
        get_operation_name(BarrierOp)  # None

    To get the full operation id a qubit stores, construct an
    :class:`~qat.experimental.system_data.canonical.operation_ids.OperationId` from the name
    and the other qubits' ids.

    :param op: The op, or its class.
    :returns: The operation's name, or ``None`` if the op has no
        :class:`OperationNameTrait`.
    """
    trait = op.get_trait(OperationNameTrait)
    return None if trait is None else trait.name
