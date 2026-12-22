# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Bind outlined Pulse sequences to their physical Qblox sequencer hardware.

This pass assigns each outlined sequence to a Qblox sequencer based on its frame's
port and carrier frequency. A sequence's frame nominally identifies a canonical channel;
when a port exposes multiple channels at the same frequency (ambiguous case), the pass
selects one deterministically: preferring a channel matching the frame's raw label, then
one matching the sequence channel_id, then defaulting to the first available candidate.

Once selected, each sequence is resolved to a sequencer binding via the allocation
strategy. When multiple sequencers can satisfy a candidate, a tie-breaker applies:
the sequencer with minimum (instrument_id, slot, sequencer_index) is chosen to ensure
deterministic and reproducible allocation across runs.

Frequency matching uses exact integer-Hz equality, consistent with the Pulse frequency
attribute and canonical channel model. Only channels actively selected by sequences consume
allocation; calibrated but unplayed channels do not reserve sequencers, enabling efficient
hardware utilization.

The pass merges existing program-owned sequencer configuration with the resolved
configuration during binding, preserving acquisition settings while enforcing canonical
module constraints.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from xdsl.context import Context
from xdsl.dialects import scf
from xdsl.dialects.arith import ConstantOp as ArithConstantOp
from xdsl.dialects.builtin import IntegerAttr, ModuleOp, StringAttr
from xdsl.passes import ModulePass
from xdsl.utils.exceptions import PassFailedException, VerifyException

from qat.experimental.conversion.pulse_to_q1.qblox_configuration.models import (
    SequencerBinding,
)
from qat.experimental.conversion.pulse_to_q1.qblox_configuration.resolution import (
    resolve_sequencer_bindings,
)
from qat.experimental.conversion.pulse_to_q1.sequence_outlining import Q1OutliningPass
from qat.experimental.dialect.pulse.ir import CreateFrameOp
from qat.experimental.dialect.pulse.utils import extract_frequency_hz
from qat.experimental.dialect.q1 import WaitSyncImmOp, WaitSyncRsOp
from qat.experimental.dialect.q1_sequence.ir.attrs import SequencerConfigAttr
from qat.experimental.dialect.q1_sequence.ir.imm_desc import (
    SequencerIndexAttr,
    SlotIndexAttr,
)
from qat.experimental.dialect.q1_sequence.ir.ops import SequenceOp
from qat.experimental.passes.pass_ordering import OrderedPass
from qat.experimental.system_data.canonical.schema import CanonicalSystemData
from qat.experimental.system_data.hardware.qblox.configuration import (
    supplied_configurations,
)
from qat.experimental.system_data.hardware.qblox.models import QbloxChannelBinding
from qat.experimental.system_data.hardware.qblox.target import (
    DEFAULT_QBLOX_TARGET,
    QbloxTargetDescription,
)
from qat.experimental.system_data.hardware.qblox.view import QbloxHardwareView
from qat.experimental.system_data.view_provider import ViewProvider


@dataclass(frozen=True)
class QbloxHardwareBindingPass(OrderedPass, ModulePass):
    """Bind each outlined sequence op to the physical Qblox sequencer it runs on.

    Each ``SequenceOp`` must contain one constant ``pulse.create_frame`` whose port and
    carrier frequency identify a canonical channel. The pass records that channel's
    allocated instrument, slot, and sequencer index on the sequence, and attaches the
    resolved sequencer and module configuration. Existing program-owned acquisition
    configuration is preserved by merging it with the resolved configuration during binding.

    :param canonical_data: Canonical data or a shared provider for its views.
    :param target_data: Qblox limits used for binding.
    """

    name = "qblox-hardware-binding"
    canonical_data: CanonicalSystemData | ViewProvider
    target_data: QbloxTargetDescription = DEFAULT_QBLOX_TARGET
    _views: ViewProvider = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_views", ViewProvider.of(self.canonical_data))

    def required_predecessors(self) -> frozenset[type[ModulePass]]:
        return frozenset({Q1OutliningPass})

    def runs_before(self) -> frozenset[type[ModulePass]]:
        from qat.experimental.conversion.pulse_to_q1.passes import Q1PulseValidationPass

        return frozenset({Q1PulseValidationPass})

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        sequence_ops = [
            sequence_op
            for sequence_op in op.body.block.ops
            if isinstance(sequence_op, SequenceOp)
        ]
        try:
            hardware_view = self._views.get(QbloxHardwareView, target_data=self.target_data)
            sequence_channel_ids = self._sequence_channel_ids(
                sequence_ops, hardware_view.channel_bindings
            )
            sequence_bindings = resolve_sequencer_bindings(
                hardware_view,
                supplied_configurations(self._views.system_data),
                sequence_channel_ids,
                self.target_data,
            )
        except (ValueError, VerifyException) as error:
            raise PassFailedException(str(error)) from error

        # Validate that all requested channels have resolved bindings
        failed_channels = [
            channel_id
            for channel_id in sequence_channel_ids
            if channel_id not in sequence_bindings
        ]
        if failed_channels:
            raise PassFailedException(
                f"Sequencer allocation failed for channels {failed_channels!r}. "
                "No Qblox sequencer available for these channels."
            )

        # Resolve each sequence with tie-breaking logic
        consumed_channel_ids: set[str] = set()
        resolved_bindings = []
        for sequence_op in sequence_ops:
            binding, selected_channel_id = self._resolve_sequence(
                sequence_op,
                hardware_view.channel_bindings,
                sequence_bindings,
                consumed_channel_ids,
            )
            consumed_channel_ids.add(selected_channel_id)
            resolved_bindings.append(binding)
        physical_allocations = [
            (binding.module_location, binding.sequencer_index)
            for binding in resolved_bindings
        ]
        if len(physical_allocations) != len(set(physical_allocations)):
            raise PassFailedException(
                "Outlined sequences resolve to a duplicate Qblox physical allocation."
            )

        _validate_synchronization_topology(sequence_ops)
        for sequence_op, binding in zip(sequence_ops, resolved_bindings, strict=True):
            self._verify_existing(sequence_op, binding)
        for sequence_op, binding in zip(sequence_ops, resolved_bindings, strict=True):
            self._bind(sequence_op, binding)

    def _sequence_channel_ids(
        self,
        sequence_ops: list[SequenceOp],
        channels: Mapping[str, QbloxChannelBinding],
    ) -> list[str]:
        """Select one canonical channel for each outlined sequence.

        A sequence's frame identifies a canonical channel by port and carrier frequency; an
        ambiguous frame maps to several channels. Selection happens in sequence order,
        preferring an explicit sequence channel identifier when it matches one of the
        available candidates. Only the selected channels are later allocated and resolved,
        so ambiguous siblings that this program never chooses do not consume sequencers.

        :param sequence_ops: The outlined sequences to bind.
        :param channels: Canonical channels keyed by identifier.
        :returns: The selected canonical channel identifier for each sequence, in order.
        :raises PassFailedException: If a sequence has no single matching frame.
        """

        consumed_channel_ids: set[str] = set()
        sequence_channel_ids: list[str] = []
        for sequence_op in sequence_ops:
            available_candidates = self._available_candidates(
                sequence_op, channels, consumed_channel_ids
            )
            selected_candidate = self._select_preferred_or_first_candidate(
                sequence_op, available_candidates
            )
            consumed_channel_ids.add(selected_candidate.channel_id)
            sequence_channel_ids.append(selected_candidate.channel_id)
        return sequence_channel_ids

    def _select_preferred_or_first_candidate(
        self,
        sequence_op: SequenceOp,
        available_candidates: list[QbloxChannelBinding],
    ) -> QbloxChannelBinding:
        """Select a candidate, preferring the frame label, then the sequence channel ID.

        The label is compared verbatim against canonical channel identifiers. It is read
        from the frame rather than from the sequence channel ID, because outlining
        normalises and deduplicates that ID, so it may no longer equal the label.
        """

        for preferred_channel_id in self._preferred_channel_ids(sequence_op):
            preferred_candidate = next(
                (
                    candidate
                    for candidate in available_candidates
                    if candidate.channel_id == preferred_channel_id
                ),
                None,
            )
            if preferred_candidate is not None:
                return preferred_candidate
        return available_candidates[0]

    def _preferred_channel_ids(self, sequence_op: SequenceOp) -> list[str]:
        """Return the canonical channel identifiers a sequence prefers, in priority order.

        :param sequence_op: The outlined sequence to inspect.
        :returns: The frame label, when present, followed by the sequence channel ID.
        """

        label = self._frame_on_sequence_port(sequence_op).label
        preferred_channel_ids = [label.data] if label is not None and label.data else []
        preferred_channel_ids.append(sequence_op.channel_id.data)
        return preferred_channel_ids

    def _available_candidates(
        self,
        sequence_op: SequenceOp,
        channels: Mapping[str, QbloxChannelBinding],
        consumed_channel_ids: set[str],
    ) -> list[QbloxChannelBinding]:
        """Return the unconsumed canonical candidates for a sequence.

        Finds all canonical channels matching the sequence's port and frame carrier
        frequency. Filters out channels already consumed by earlier sequences in the pass.
        """

        carrier, candidates = self._frame_candidates(sequence_op, channels)
        available_candidates = [
            candidate
            for candidate in candidates
            if candidate.channel_id not in consumed_channel_ids
        ]
        if not available_candidates:
            raise PassFailedException(
                f"Sequence {sequence_op.channel_id.data!r} maps to {len(candidates)} "
                f"canonical channels for port {sequence_op.port_id.data!r} at "
                f"{carrier} Hz, but none are available."
            )
        return available_candidates

    def _frame_candidates(
        self,
        sequence_op: SequenceOp,
        channels: Mapping[str, QbloxChannelBinding],
    ) -> tuple[float, list[QbloxChannelBinding]]:
        """Return the carrier and canonical channels a sequence's frame maps to.

        :param sequence_op: The outlined sequence to inspect.
        :param channels: Canonical channels keyed by identifier.
        :returns: The frame carrier frequency and the channels matching the sequence's port
            at that frequency.
        :raises PassFailedException: If the sequence does not contain exactly one
            ``pulse.create_frame`` matching its port.
        """

        carrier = extract_frequency_hz(self._frame_on_sequence_port(sequence_op))

        candidates = [
            channel
            for channel in channels.values()
            if channel.port_id == sequence_op.port_id.data
            and channel.carrier_frequency == carrier
        ]
        return carrier, candidates

    def _frame_on_sequence_port(self, sequence_op: SequenceOp) -> CreateFrameOp:
        """Return the single frame a sequence creates on its port.

        :param sequence_op: The outlined sequence to inspect.
        :returns: The sequence's ``pulse.create_frame`` matching its port.
        :raises PassFailedException: If the sequence does not contain exactly one
            ``pulse.create_frame`` matching its port.
        """

        frames = [
            nested
            for nested in sequence_op.walk()
            if isinstance(nested, CreateFrameOp) and nested.port == sequence_op.port_id
        ]
        if len(frames) != 1:
            raise PassFailedException(
                f"Sequence {sequence_op.channel_id.data!r} must contain exactly one "
                f"pulse.create_frame matching port {sequence_op.port_id.data!r} before "
                "Qblox hardware binding."
            )
        return frames[0]

    def _resolve_sequence(
        self,
        sequence_op: SequenceOp,
        channels: Mapping[str, QbloxChannelBinding],
        bindings: Mapping[str, SequencerBinding],
        consumed_channel_ids: set[str],
    ) -> tuple[SequencerBinding, str]:
        """Resolve the sequencer binding for a sequence.

        Selects a canonical channel from available candidates (preferring the frame label,
        then the sequence channel_id), retrieves its sequencer binding, and applies a
        tie-breaker if multiple candidates have bindings.

        The tie-breaker ensures deterministic selection: when multiple candidates have
        resolved sequencer bindings, the one with the minimum (instrument_id, slot,
        sequencer_index) tuple is returned.

        :param sequence_op: The outlined sequence to resolve.
        :param channels: Canonical channels keyed by identifier.
        :param bindings: Resolved sequencer bindings keyed by canonical channel.
        :param consumed_channel_ids: Canonical channels already assigned to a previous
            sequence during this pass application.
        :returns: Tuple of (sequencer binding, selected channel_id).
        :raises PassFailedException: If the frame does not map to any available canonical
            channel with a resolved sequencer.
        """

        available_candidates = self._available_candidates(
            sequence_op, channels, consumed_channel_ids
        )
        selected_candidate = self._select_preferred_or_first_candidate(
            sequence_op, available_candidates
        )
        selected_binding = bindings.get(selected_candidate.channel_id)
        if selected_binding is not None:
            return selected_binding, selected_candidate.channel_id

        resolved_candidates = [
            (candidate.channel_id, bindings[candidate.channel_id])
            for candidate in available_candidates
            if candidate.channel_id in bindings
        ]
        if len(resolved_candidates) == 0:
            # Distinguish between preferred channel unavailable vs no binding found
            is_preferred = selected_candidate.channel_id in self._preferred_channel_ids(
                sequence_op
            )
            if is_preferred:
                ch_id = selected_candidate.channel_id
                raise PassFailedException(
                    f"Can't find binding for preferred channel {ch_id!r}; "
                    "Pulse channel not assigned to any QBlox sequencer."
                )
            # Include at least one candidate channel in the error for debugging
            first_candidate = available_candidates[0].channel_id
            seq_id = sequence_op.channel_id.data
            raise PassFailedException(
                f"No available sequencer binding found for any candidate of "
                f"sequence {seq_id!r}; candidate {first_candidate!r} "
                "has no allocated sequencer."
            )
        # Tie-breaker if multiple candidates are available; gives a deterministic choice
        selected_channel_id, best_binding = min(
            resolved_candidates,
            key=lambda item: (
                item[1].module_location.instrument_id,
                item[1].module_location.slot,
                item[1].sequencer_index,
            ),
        )
        return best_binding, selected_channel_id

    def _verify_existing(self, sequence_op: SequenceOp, binding: SequencerBinding) -> None:
        """Verify a sequence's existing allocation against the resolved binding.

        Runs after resolution but before binding to catch conflicts early. Allows sequences
        to carry partial or unspecified allocation (None values), but rejects any mismatch
        between existing and canonical values. This protects against sequences that were
        pre-allocated to an invalid or conflicting sequencer.

        :param sequence_op: The outlined sequence being bound.
        :param binding: The resolved binding from canonical system data.
        :raises PassFailedException: If existing allocation (instrument, slot, sequencer)
            contradicts the canonical binding, or if module configuration conflicts.
        """

        expected = (
            StringAttr(binding.module_location.instrument_id),
            SlotIndexAttr(binding.module_location.slot),
            SequencerIndexAttr(binding.sequencer_index),
        )
        existing = (
            sequence_op.instrument_id,
            sequence_op.slot_idx,
            sequence_op.seq_idx,
        )
        if any(value is not None for value in existing) and existing != expected:
            raise PassFailedException(
                f"Sequence {sequence_op.channel_id.data!r} has physical allocation "
                "conflicting with the canonical system data."
            )
        if (
            sequence_op.module_config is not None
            and sequence_op.module_config != binding.module_config
        ):
            raise PassFailedException(
                f"Sequence {sequence_op.channel_id.data!r} has module configuration "
                "conflicting with the canonical system data."
            )

    def _bind(self, sequence_op: SequenceOp, binding: SequencerBinding) -> None:
        """Record the resolved allocation and configuration on a sequence.

        :param sequence_op: The outlined sequence being bound (modified in-place).
        :param binding: The resolved binding from canonical allocation.
        :raises PassFailedException: If sequencer configuration merge fails, indicating an
            irreconcilable conflict between existing and canonical settings.
        """

        try:
            enable_sync = any(
                isinstance(operation, WaitSyncImmOp | WaitSyncRsOp)
                for operation in sequence_op.walk()
            )
            generated_config = SequencerConfigAttr(enable_sync=enable_sync)
            sequencer_config = (
                generated_config
                if sequence_op.sequencer_config is None
                else sequence_op.sequencer_config.merge_bound(generated_config)
            ).merge_bound(binding.sequencer_config)
        except VerifyException as error:
            raise PassFailedException(
                f"Sequence {sequence_op.channel_id.data!r} has sequencer configuration "
                f"conflicting with the canonical system data: {error}"
            ) from error
        sequence_op.properties["instrument_id"] = StringAttr(
            binding.module_location.instrument_id
        )
        sequence_op.properties["slot_idx"] = SlotIndexAttr(binding.module_location.slot)
        sequence_op.properties["seq_idx"] = SequencerIndexAttr(binding.sequencer_index)
        sequence_op.properties["sequencer_config"] = sequencer_config
        sequence_op.properties["module_config"] = binding.module_config


def _validate_synchronization_topology(sequence_ops: list[SequenceOp]) -> None:
    """Reject incompatible party-line barrier structures before enabling synchronization.

    Every participating sequence must encounter barriers in the same region/loop structure
    and with the same static loop trip counts. Otherwise one sequencer can wait at a barrier
    that its peers never reach.
    """

    participants = [
        (sequence_op.channel_id.data, topology)
        for sequence_op in sequence_ops
        if (
            topology := _region_synchronization_topology(
                sequence_op.body.block.ops, sequence_op
            )
        )
    ]
    if len(participants) < 2:
        return

    expected_channel, expected_topology = participants[0]
    for channel, topology in participants[1:]:
        if topology != expected_topology:
            raise PassFailedException(
                "Synchronized sequences require matching wait_sync barrier topology, but "
                f"{expected_channel!r} has {expected_topology} and {channel!r} has "
                f"{topology}."
            )


def _region_synchronization_topology(
    operations,
    sequence_op: SequenceOp,
) -> tuple[object, ...]:
    """Build the synchronization-only structure for one operation range.

    Non-synchronizing operations are omitted. A loop is retained only when its body contains
    a barrier, together with its static trip count and nested topology.

    :param operations: Ordered operations in the sequence or loop body.
    :param sequence_op: Owning sequence, used to identify invalid loop bounds.
    :returns: Ordered barrier and loop nodes for the operation range.
    :raises PassFailedException: If a barrier is enclosed by a loop whose trip count cannot
        be determined statically.
    """

    topology: list[object] = []
    for operation in operations:
        if isinstance(operation, WaitSyncImmOp | WaitSyncRsOp):
            topology.append("wait_sync")
        elif isinstance(operation, scf.ForOp):
            body_topology = _region_synchronization_topology(
                operation.body.block.ops, sequence_op
            )
            if body_topology:
                topology.append(
                    ("loop", _static_trip_count(operation, sequence_op), body_topology)
                )
    return tuple(topology)


def _static_trip_count(loop: scf.ForOp, sequence_op: SequenceOp) -> int:
    """Return the number of iterations executed by a static ``scf.for``.

    :param loop: Loop whose lower bound, upper bound, and step are inspected.
    :param sequence_op: Owning sequence, used to identify invalid synchronization IR.
    :returns: The number of loop iterations.
    :raises PassFailedException: If any bound is dynamic or the step is zero.
    """

    bounds: list[int] = []
    for value in (loop.lb, loop.ub, loop.step):
        owner = value.owner
        if not isinstance(owner, ArithConstantOp) or not isinstance(
            owner.value, IntegerAttr
        ):
            raise PassFailedException(
                "Dynamic For loop bounds not currently supported. "
                f"Sequence {sequence_op.channel_id.data!r} has wait_sync inside the loop, "
                "so synchronization topology cannot be proven."
            )
        bounds.append(owner.value.value.data)
    lower, upper, step = bounds
    if step == 0:
        raise PassFailedException(
            f"Sequence {sequence_op.channel_id.data!r} has wait_sync inside an scf.for "
            "with a zero step."
        )
    return len(range(lower, upper, step))
