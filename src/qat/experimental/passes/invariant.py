# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Proof of concept for opt-in invariants in experimental xDSL pass pipelines.

The runner controls check timing. Caller-supplied policies define phase activation and
verification without adding invariant logic to each transformation.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from xdsl.context import Context
from xdsl.dialects.builtin import ModuleOp
from xdsl.passes import ModulePass

from qat.experimental.passes.pass_ordering import OrderedPassPipeline


class InvariantPolicy(Protocol):
    """Define an invariant and the successful pass that makes it mandatory.

    Pipeline composition supplies the entry contract, activation predicate and verifier. The
    verifier must not modify IR. The runner owns per-execution activation, so policies must
    not retain compilation-local state on themselves, passes or the xDSL context.
    """

    @property
    def initially_active(self) -> bool:
        """Declare whether the input must satisfy the invariant before any pass runs.

        :returns: Whether to verify the entry, including for an empty pipeline.
        """

    def is_established_by(self, pass_: ModulePass) -> bool:
        """Decide whether a successful pass starts the required invariant phase.

        Called only while inactive. A true result requests verification of this pass's
        output before a callback or the next pass can observe it.

        :param pass_: The pass that returned successfully.
        :returns: Whether this pass establishes the invariant's required phase.
        """

    def verify(self, ctx: Context, op: ModuleOp, checked_stage: str | None) -> None:
        """Check the current module without modifying it.

        Returning normally accepts the module. Raise an implementation-specific
        exception to reject it. The runner propagates that exception unchanged.

        :param ctx: The same context supplied to the pipeline and its passes.
        :param op: Current module, either at entry or after a successful pass.
        :param checked_stage: Producer pass name for diagnostics, or ``None`` for
            entry. The checked producer is not necessarily the origin of a defect.
        """


@dataclass(frozen=True, init=False)
class InvariantPassPipeline(OrderedPassPipeline):
    """Check successful pass outputs once a caller-defined invariant becomes active.

    An active entry is checked before any pass, even for an empty pipeline. Otherwise,
    checks start at the successful output of an establishing pass and continue through
    every later output, including a sole or final pass. Activation resets for each
    :meth:`apply` call, allowing the same pipeline and policy to be reused.

    Callbacks are non-mutating observers and run only between passes, after any required
    check. Represent IR-changing callbacks as passes so their output can be checked.

    Nested pipelines are opaque: the outer runner checks their output, not their inner
    boundaries. Inner consumers need their own runner and entry or activation contract.
    """

    invariant: InvariantPolicy

    def __init__(
        self,
        passes: tuple[ModulePass, ...],
        invariant: InvariantPolicy,
        callback: Callable[[ModulePass, ModuleOp, ModulePass], None] | None = None,
    ) -> None:
        """Store the execution configuration and validate declared pass ordering.

        :param passes: Pass instances in their execution order.
        :param invariant: Policy supplying the entry contract, establishing-pass predicate
            and read-only verifier.
        :param callback: Optional non-mutating observer receiving the completed pass,
            current module and following pass.
        :raises xdsl.utils.exceptions.VerifyException: If declared pass ordering constraints
            are violated.
        """
        object.__setattr__(self, "invariant", invariant)
        super().__init__(passes, callback)

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        """Transform the module in place under the configured invariant contract.

        Pass, policy and callback exceptions propagate unchanged and stop execution.
        Failed transformations do not trigger output verification, and module mutations
        are not rolled back.

        :param ctx: Context passed unchanged to every transformation and policy check.
        :param op: Caller-owned module transformed in place.
        :returns: ``None`` once all passes and required checks have succeeded.
        """
        active = self.invariant.initially_active
        if active:
            self.invariant.verify(ctx, op, None)

        for index, pass_ in enumerate(self.passes):
            pass_.apply(ctx, op)
            active = active or self.invariant.is_established_by(pass_)
            if active:
                self.invariant.verify(ctx, op, pass_.name)
            if self.callback is not None and index + 1 < len(self.passes):
                self.callback(pass_, op, self.passes[index + 1])
