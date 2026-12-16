# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""The Gate dialect models quantum programs at the gate level.

It is the entry point of the compiler: gate-level programs are optimised, placed
(algorithmic qubits mapped to physical qubits) and then lowered to pulses.
"""

from xdsl.ir import Dialect

from .ops import (
    AllocateAlgorithmicQubitOp,
    AllocatePhysicalQubitOp,
    AllocateQubitOp,
    BarrierOp,
    CXOp,
    CZOp,
    DeallocateQubitOp,
    ECROp,
    HOp,
    IdentityOp,
    MeasureOp,
    ResetOp,
    RZOp,
    SXOp,
    U3Op,
    XOp,
)
from .traits import CliffordTrait, OperationNameTrait, get_operation_name
from .types import AlgorithmicQubitType, PhysicalQubitType, QubitType

_ops = [
    AllocateQubitOp,
    AllocateAlgorithmicQubitOp,
    AllocatePhysicalQubitOp,
    DeallocateQubitOp,
    MeasureOp,
    HOp,
    XOp,
    SXOp,
    CZOp,
    CXOp,
    ECROp,
    RZOp,
    U3Op,
    ResetOp,
    IdentityOp,
    BarrierOp,
]

# Traits are exported for ops to use, not registered: a dialect registers interfaces.
_traits = [CliffordTrait, OperationNameTrait]

# QubitType is abstract, so it is exported for type checks but not registered.
_types = [AlgorithmicQubitType, PhysicalQubitType]

Gate = Dialect("gate", _ops, _types)

_all_classes = _ops + _traits + _types

__all__ = ["Gate", "QubitType", "get_operation_name"] + [
    cls_.__name__ for cls_ in _all_classes
]
