# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Lifecycle checks for the experimental invariant runner."""

from dataclasses import dataclass

import pytest
from xdsl.context import Context
from xdsl.dialects.builtin import ModuleOp
from xdsl.passes import ModulePass, PassPipeline
from xdsl.utils.exceptions import VerifyException

from qat.experimental.passes.invariant import InvariantPassPipeline
from qat.experimental.passes.pass_ordering import OrderedPass


@dataclass(frozen=True)
class _Pass(ModulePass):
    name = "test-pass"
    events: list
    failure: Exception | None = None

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        self.events.append(self)
        if self.failure is not None:
            raise self.failure


class _EstablishPass(_Pass):
    name = "establish"


@dataclass(frozen=True)
class _Policy:
    events: list
    initially_active: bool = False
    failure: Exception | None = None

    def is_established_by(self, pass_: ModulePass) -> bool:
        return isinstance(pass_, _EstablishPass)

    def verify(self, ctx: Context, op: ModuleOp, checked_stage: str | None) -> None:
        self.events.append(checked_stage)
        if self.failure is not None:
            raise self.failure


@pytest.mark.parametrize("pass_count", [0, 1, 3])
@pytest.mark.parametrize("initially_active", [False, True])
def test_entry_and_all_successful_outputs_are_checked(pass_count, initially_active):
    events = []
    passes = tuple(_Pass(events) for _ in range(pass_count))
    pipeline = InvariantPassPipeline(
        passes, invariant=_Policy(events, initially_active=initially_active)
    )

    pipeline.apply(Context(), ModuleOp([]))

    expected = [None] if initially_active else []
    for pass_ in passes:
        expected.append(pass_)
        if initially_active:
            expected.append(pass_.name)
    assert events == expected


@pytest.mark.parametrize("following_passes", [0, 1, 2])
def test_activation_checks_establishing_and_later_passes(following_passes):
    events = []
    before = _Pass(events)
    establish = _EstablishPass(events)
    following = tuple(_Pass(events) for _ in range(following_passes))
    pipeline = InvariantPassPipeline(
        (before, establish, *following), invariant=_Policy(events)
    )

    pipeline.apply(Context(), ModuleOp([]))

    expected = [before, establish, establish.name]
    for pass_ in following:
        expected.extend([pass_, pass_.name])
    assert events == expected


@pytest.mark.parametrize("pass_count", [0, 1, 3])
def test_callbacks_retain_native_placement_and_pass_identity(pass_count):
    events = []
    callback_events = []
    passes = tuple(_Pass(events) for _ in range(pass_count))
    module = ModuleOp([])

    def callback(previous, current_module, following):
        assert current_module is module
        assert events[-1] == previous.name
        callback_events.append((previous, following))
        events.append("callback")

    InvariantPassPipeline(passes, _Policy(events, initially_active=True), callback).apply(
        Context(), module
    )

    assert len(callback_events) == max(pass_count - 1, 0)
    for index, (previous, following) in enumerate(callback_events):
        assert previous is passes[index]
        assert following is passes[index + 1]
    assert events == (
        [None]
        + [
            event
            for index, pass_ in enumerate(passes)
            for event in (
                [pass_, pass_.name, "callback"]
                if index + 1 < pass_count
                else [pass_, pass_.name]
            )
        ]
    )


def test_transformation_failure_is_not_replaced_by_output_verification():
    events = []
    failure = RuntimeError("original transformation failure")
    failing = _EstablishPass(events, failure=failure)
    pipeline = InvariantPassPipeline((failing, _Pass(events)), invariant=_Policy(events))

    with pytest.raises(RuntimeError) as caught:
        pipeline.apply(Context(), ModuleOp([]))

    assert caught.value is failure
    assert events == [failing]


def test_verifier_failure_stops_before_callback_and_consumer():
    events = []
    failure = RuntimeError("invariant failure")
    establish = _EstablishPass(events)
    pipeline = InvariantPassPipeline(
        (establish, _Pass(events)),
        _Policy(events, failure=failure),
        lambda *_: events.append("callback"),
    )

    with pytest.raises(RuntimeError) as caught:
        pipeline.apply(Context(), ModuleOp([]))

    assert caught.value is failure
    assert events == [establish, establish.name]


def test_callback_failure_stops_before_next_pass():
    events = []
    failure = RuntimeError("callback failure")
    establish = _EstablishPass(events)

    def callback(*_):
        raise failure

    pipeline = InvariantPassPipeline((establish, _Pass(events)), _Policy(events), callback)

    with pytest.raises(RuntimeError) as caught:
        pipeline.apply(Context(), ModuleOp([]))

    assert caught.value is failure
    assert events == [establish, establish.name]


def test_failed_entry_stops_before_any_transformation():
    events = []
    failure = RuntimeError("entry failure")
    pipeline = InvariantPassPipeline(
        (_Pass(events),),
        invariant=_Policy(events, initially_active=True, failure=failure),
    )

    with pytest.raises(RuntimeError) as caught:
        pipeline.apply(Context(), ModuleOp([]))

    assert caught.value is failure
    assert events == [None]


def test_activation_does_not_leak_between_runs():
    events = []
    establish = _EstablishPass(events)
    pipeline = InvariantPassPipeline((establish,), invariant=_Policy(events))
    context = Context()

    pipeline.apply(context, ModuleOp([]))
    pipeline.apply(context, ModuleOp([]))

    assert events == [establish, establish.name, establish, establish.name]


def test_failed_run_does_not_activate_the_next_entry():
    events = []
    failure = RuntimeError("invariant failure")
    establish = _EstablishPass(events)
    pipeline = InvariantPassPipeline(
        (establish,), invariant=_Policy(events, failure=failure)
    )
    context = Context()

    with pytest.raises(RuntimeError) as first:
        pipeline.apply(context, ModuleOp([]))
    with pytest.raises(RuntimeError) as second:
        pipeline.apply(context, ModuleOp([]))

    assert first.value is second.value is failure
    assert events == [establish, establish.name, establish, establish.name]


@dataclass(frozen=True)
class _NestedPass(ModulePass):
    name = "nested"
    pipeline: PassPipeline

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        self.pipeline.apply(ctx, op)


@pytest.mark.parametrize("inner_checks", [False, True])
def test_nested_boundaries_require_their_own_policy(inner_checks):
    events = []
    inner_pass = _Pass(events)
    inner = (
        InvariantPassPipeline(
            (inner_pass,), invariant=_Policy(events, initially_active=True)
        )
        if inner_checks
        else PassPipeline((inner_pass,))
    )
    outer_pass = _NestedPass(inner)

    InvariantPassPipeline(
        (outer_pass,), invariant=_Policy(events, initially_active=True)
    ).apply(Context(), ModuleOp([]))

    assert events == (
        [None, None, inner_pass, inner_pass.name, outer_pass.name]
        if inner_checks
        else [None, inner_pass, outer_pass.name]
    )


class _RequiresEstablish(OrderedPass, _Pass):
    def required_predecessors(self) -> frozenset[type[ModulePass]]:
        return frozenset({_EstablishPass})


def test_ordering_validation_is_retained():
    events = []

    with pytest.raises(VerifyException, match="requires 'establish'"):
        InvariantPassPipeline((_RequiresEstablish(events),), invariant=_Policy(events))
