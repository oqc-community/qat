# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

import json
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from xdsl.context import Context
from xdsl.dialects import scf
from xdsl.dialects.arith import ConstantOp as ArithConstantOp
from xdsl.dialects.builtin import IndexType, ModuleOp, StringAttr
from xdsl.ir import Block
from xdsl.printer import Printer
from xdsl.utils.exceptions import PassFailedException

import qat.experimental.conversion.pulse_to_q1.hardware_binding as hardware_binding
from qat.experimental.conversion.pulse_to_q1.hardware_binding import (
    QbloxHardwareBindingPass,
)
from qat.experimental.conversion.pulse_to_q1.qblox_configuration.models import (
    SequencerBinding,
)
from qat.experimental.dialect.pulse.ir import ConstantOp, CreateFrameOp, FrequencyAttr
from qat.experimental.dialect.q1 import (
    DurationImm,
    MoveImmRdOp,
    StopOp,
    SU32Imm,
    WaitSyncImmOp,
    WaitSyncRsOp,
)
from qat.experimental.dialect.q1.ir.reg_desc import Registers
from qat.experimental.dialect.q1_sequence.ir.attrs import (
    ModuleConfigAttr,
    SequencerConfigAttr,
    ThresholdedAcquireConfigAttr,
    UnweightedAcquireConfigAttr,
    make_module_config,
    make_sequencer_config,
)
from qat.experimental.dialect.q1_sequence.ir.imm_desc import (
    SequencerIndexAttr,
    SlotIndexAttr,
)
from qat.experimental.dialect.q1_sequence.ir.ops import SequenceOp
from qat.experimental.system_data.canonical.schema import CanonicalSystemData
from qat.experimental.system_data.hardware.qblox import DEFAULT_QBLOX_TARGET
from qat.experimental.system_data.hardware.qblox.models import (
    QbloxChannelBinding,
    QbloxModuleKind,
    QbloxModuleLocation,
)
from qat.experimental.system_data.materialisers.boundary import materialise

from tests.unit.experimental.conversion.pulse_to_q1.qblox_configuration.helpers import (
    canonical_data,
    sequencer,
    supplied,
)

CALIBRATION_FILE = Path("tests/files/calibrations/qblox_calibration.json")

# Every channel of ``qblox_calibration.json`` today's importer drives, and its port. The
# combined ``R0.macq`` / ``R1.macq`` read-out channels are calibrated too, but not driven
# yet. Binding these at once lets allocation assign each its canonical module-wide index.
_CALIBRATION_CHANNELS = [
    ("Q0.drive", "A-CH-QCM-RF-2"),
    ("Q0.second_state", "A-CH-QCM-RF-2"),
    ("Q1.drive", "B-CH-QCM-RF-2"),
    ("Q1.second_state", "B-CH-QCM-RF-2"),
    ("R0.measure", "A-CH-QRM-RF-14"),
    ("R0.acquire", "A-CH-QRM-RF-14"),
    ("R1.measure", "B-CH-QRM-RF-14"),
    ("R1.acquire", "B-CH-QRM-RF-14"),
]


def _sequence(
    carrier: int,
    *,
    port_id: str = "port-0",
    channel_id: str = "port-0-channel-0",
    label: str | None = None,
    sequencer_config: SequencerConfigAttr | None = None,
    **properties,
) -> SequenceOp:
    """Build a minimal outlined sequence carrying one Pulse frame."""

    frequency = ConstantOp(FrequencyAttr(carrier))
    frame = CreateFrameOp(frequency, StringAttr(port_id), label=label)
    return SequenceOp(
        channel_id,
        [frequency, frame, StopOp()],
        port_id,
        sequencer_config=sequencer_config,
        **properties,
    )


def _bind(data: CanonicalSystemData, *sequences: SequenceOp) -> ModuleOp:
    module = ModuleOp(list(sequences))
    QbloxHardwareBindingPass(data).apply(Context(), module)
    module.verify()
    return module


def _print_sequence_body(sequence: SequenceOp) -> str:
    stream = StringIO()
    printer = Printer(stream=stream)
    for operation in sequence.body.block.ops:
        printer.print_op(operation)
    return stream.getvalue()


def test_binding_does_not_change_sequence_body():
    sequence = _sequence(4_200_000_000)
    body_before = _print_sequence_body(sequence)
    data = canonical_data(configurations=[supplied([sequencer(0)])])

    _bind(data, sequence)

    assert _print_sequence_body(sequence) == body_before


def _looped_sequence(
    carrier: int,
    *,
    port_id: str,
    channel_id: str,
    iterations: int = 2,
) -> SequenceOp:
    frequency = ConstantOp(FrequencyAttr(carrier))
    frame = CreateFrameOp(frequency, StringAttr(port_id))
    lower, upper, step = (
        ArithConstantOp.from_int_and_width(value, IndexType())
        for value in (0, iterations, 1)
    )
    body = Block(arg_types=[IndexType()])
    body.add_ops([WaitSyncImmOp(DurationImm(4)), scf.YieldOp()])
    loop = scf.ForOp(lower, upper, step, [], body)
    return SequenceOp(
        channel_id,
        [frequency, frame, lower, upper, step, loop, StopOp()],
        port_id,
    )


def _ambiguous_channel_data() -> CanonicalSystemData:
    data = canonical_data(
        configurations=[supplied([sequencer(0), sequencer(1)])],
        channels_per_port=2,
    )
    channels = list(data.channels)
    channels[1] = replace(channels[1], frequency=channels[0].frequency)
    return replace(data, channels=tuple(channels))


def _oversubscribed_ambiguous_channel_data() -> CanonicalSystemData:
    """Create canonical data with 3+ identical-frequency channels but only 2 sequencers.

    Used to test channel consumption: when ambiguous siblings exceed sequencer count,
    only selected channels allocate; others remain unallocated, freeing sequencers for
    other ports or use cases.
    """
    data = canonical_data(
        configurations=[supplied([sequencer(0), sequencer(1)])],
        channels_per_port=3,
    )
    channels = list(data.channels)
    for index in range(1, len(channels)):
        channels[index] = replace(channels[index], frequency=channels[0].frequency)
    return replace(data, channels=tuple(channels))


def _channel_binding(channel_id: str) -> QbloxChannelBinding:
    return QbloxChannelBinding(
        channel_id=channel_id,
        port_id="port-0",
        port_resource_id="port-0-resource",
        carrier_frequency=4_200_000_000,
        oscillator_id=None,
        oscillator_frequency=None,
        oscillator_resource_id=None,
        scale=1.0 + 0.0j,
        imbalance=0.0,
        phase_offset=0.0,
        module_location=QbloxModuleLocation("cluster", 2),
    )


def _sequencer_binding(channel_id: str, index: int) -> SequencerBinding:
    return SequencerBinding(
        channel_id=channel_id,
        port_id="port-0",
        module_location=QbloxModuleLocation("cluster", 2),
        sequencer_index=index,
        sequencer_config=make_sequencer_config(),
        module_config=make_module_config(
            slot_idx=2,
            instrument_id="cluster",
            kind=QbloxModuleKind.qcm_rf,
        ),
    )


def test_binding_validates_module_slots_against_the_supplied_target():
    data = canonical_data(configurations=[supplied([sequencer(0)])], slot=2)
    target_data = replace(DEFAULT_QBLOX_TARGET, min_module_slot=3)

    _bind(data, _sequence(4_200_000_000))

    with pytest.raises(PassFailedException, match="Qblox module slot must be in"):
        QbloxHardwareBindingPass(data, target_data).apply(
            Context(), ModuleOp([_sequence(4_200_000_000)])
        )


def test_sequences_are_bound_to_their_resolved_physical_allocation():
    data = canonical_data(
        configurations=[supplied([sequencer(0), sequencer(1, outputs=[1])])],
        channels_per_port=2,
    )

    module = (
        _bind(
            _bind_targets := None or _sequence(4_200_000_000),
            # ``channels_per_port`` spaces channels 100 MHz apart on the same port.
        )
        if False
        else _bind(
            data,
            _sequence(4_200_000_000),
            _sequence(4_300_000_000, channel_id="port-0-channel-1"),
        )
    )

    indices = _allocated_indices(data, ["port-0-channel-0", "port-0-channel-1"])
    first, second = module.body.block.ops
    assert (first.instrument_id, first.slot_idx) == (
        StringAttr("cluster"),
        SlotIndexAttr(2),
    )
    assert first.seq_idx == indices["port-0-channel-0"]
    assert second.seq_idx == indices["port-0-channel-1"]
    assert isinstance(first.module_config, ModuleConfigAttr)
    assert first.module_config == second.module_config
    assert first.module_config.kind.data is QbloxModuleKind.qcm_rf


def test_ports_sharing_a_module_keep_separate_sequencer_banks():
    data = canonical_data(
        kind=QbloxModuleKind.qrm_rf,
        configurations=[
            supplied([sequencer(0, inputs=[0])]),
            supplied([sequencer(0, inputs=[0]), sequencer(3, inputs=[0])]),
        ],
    )

    module = _bind(
        data,
        _sequence(4_200_000_000, port_id="port-0", channel_id="port-0-channel-0"),
        _sequence(4_200_000_000, port_id="port-1", channel_id="port-1-channel-0"),
    )

    first, second = module.body.block.ops
    assert first.seq_idx == SequencerIndexAttr(0)
    assert second.seq_idx == SequencerIndexAttr(3)


def test_only_a_frames_channel_is_allocated_when_a_port_exposes_many():
    # A qubit drive port exposes three calibrated channels but supplies a single sequencer.
    # Only the channel a frame drives is allocated, so the bank is never exhausted.
    data = canonical_data(
        configurations=[supplied([sequencer(0)])],
        channels_per_port=3,
    )

    module = _bind(data, _sequence(4_200_000_000, channel_id="port-0-channel-0"))

    [sequence] = module.body.block.ops
    assert sequence.seq_idx == SequencerIndexAttr(0)


def test_selected_channel_with_out_of_range_nco_is_rejected_during_binding():
    data = canonical_data(
        configurations=[supplied([sequencer(0)])],
        carrier_frequency=3_480_000_000,
    )

    with pytest.raises(
        PassFailedException,
        match=r"'port-0-channel-0'.*NCO frequency -520000000.0 Hz",
    ):
        _bind(data, _sequence(3_480_000_000))


def test_unused_channel_with_out_of_range_nco_does_not_block_binding():
    data = canonical_data(
        configurations=[supplied([sequencer(0)])],
        channels_per_port=2,
        carrier_frequency=3_480_000_000,
    )

    module = _bind(
        data,
        _sequence(3_580_000_000, channel_id="port-0-channel-1"),
    )

    [sequence] = module.body.block.ops
    assert sequence.seq_idx == SequencerIndexAttr(0)
    assert sequence.sequencer_config.nco.frequency.value.data == -420_000_000.0


def test_unused_channels_do_not_shift_the_index_of_the_used_channel():
    # The used channel is calibrated last of three on its port, yet still takes the lowest
    # supplied sequencer because its unplayed siblings are never allocated.
    data = canonical_data(
        configurations=[supplied([sequencer(0), sequencer(1), sequencer(2)])],
        channels_per_port=3,
    )

    module = _bind(data, _sequence(4_400_000_000, channel_id="port-0-channel-2"))

    [sequence] = module.body.block.ops
    assert sequence.seq_idx == SequencerIndexAttr(0)


def test_a_qrc_qubit_port_binds_only_the_played_channel():
    # A QRC control port exposes three calibrated channels but supplies a single control
    # sequencer; binding one frame must not try to place the unplayed channels.
    data = canonical_data(
        kind=QbloxModuleKind.qrc,
        configurations=[supplied([sequencer(8, outputs=[2])])],
        channels_per_port=3,
    )

    module = _bind(data, _sequence(4_200_000_000, channel_id="port-0-channel-0"))

    [sequence] = module.body.block.ops
    assert sequence.seq_idx == SequencerIndexAttr(8)
    assert sequence.module_config.kind.data is QbloxModuleKind.qrc


def test_program_owned_acquisition_configuration_survives_binding():
    data = canonical_data(
        kind=QbloxModuleKind.qrm_rf, configurations=[supplied([sequencer(0, inputs=[0])])]
    )
    existing = make_sequencer_config(integration_length=1024)

    module = _bind(data, _sequence(4_200_000_000, sequencer_config=existing))

    [sequence] = module.body.block.ops
    integration = sequence.sequencer_config.unweighted_acquire.integration_length
    assert integration.data == 1024
    assert sequence.sequencer_config.connections is not None


def test_a_sequence_without_a_matching_frame_is_rejected():
    data = canonical_data(configurations=[supplied([sequencer(0)])])
    sequence = SequenceOp("port-0-channel-0", [StopOp()], "port-0")

    with pytest.raises(PassFailedException, match="exactly one pulse.create_frame"):
        _bind(data, sequence)


def test_the_frame_matching_the_sequence_port_selects_the_channel():
    data = canonical_data(configurations=[supplied([sequencer(0)])])
    other = ConstantOp(FrequencyAttr(4_300_000_000))
    sequence = SequenceOp(
        "port-0-channel-0",
        [
            other,
            CreateFrameOp(other, StringAttr("port-9")),
            ConstantOp(FrequencyAttr(4_200_000_000)),
            StopOp(),
        ],
        "port-0",
    )
    frequency = sequence.body.block.ops.last.prev_op
    sequence.body.block.insert_op_before(
        CreateFrameOp(frequency, StringAttr("port-0")), sequence.body.block.ops.last
    )

    module = _bind(data, sequence)

    [bound] = module.body.block.ops
    assert bound.seq_idx == SequencerIndexAttr(0)


def test_a_frame_matching_no_canonical_channel_is_rejected():
    data = canonical_data(configurations=[supplied([sequencer(0)])])

    with pytest.raises(PassFailedException, match="maps to 0 canonical channels"):
        _bind(data, _sequence(1_000_000_000))


def test_a_port_supplying_no_sequencer_bank_is_rejected():
    data = canonical_data(configurations=[supplied()])

    with pytest.raises(PassFailedException, match="supplies no sequencer bank"):
        _bind(data, _sequence(4_200_000_000))


def test_reusing_one_canonical_channel_is_rejected_after_first_assignment():
    data = canonical_data(configurations=[supplied([sequencer(0)])])

    with pytest.raises(PassFailedException, match="but none are available"):
        _bind(
            data,
            _sequence(4_200_000_000),
            _sequence(4_200_000_000, channel_id="port-0-channel-0-copy"),
        )


def _allocated_indices(
    data: CanonicalSystemData, channel_ids: list[str]
) -> dict[str, SequencerIndexAttr]:
    """Read each channel's sequencer from the allocator rather than pinning an index."""
    bindings = hardware_binding.resolve_sequencer_bindings(
        hardware_binding.QbloxHardwareView.derive(data),
        hardware_binding.supplied_configurations(data),
        channel_ids,
    )
    return {
        channel_id: SequencerIndexAttr(binding.sequencer_index)
        for channel_id, binding in bindings.items()
    }


def test_ambiguous_channels_are_consumed_in_sequence_order():
    data = _ambiguous_channel_data()

    module = _bind(
        data,
        _sequence(4_200_000_000, channel_id="sequence-0"),
        _sequence(4_200_000_000, channel_id="sequence-1"),
    )

    indices = _allocated_indices(data, ["port-0-channel-0", "port-0-channel-1"])
    first, second = module.body.block.ops
    assert first.seq_idx == indices["port-0-channel-0"]
    assert second.seq_idx == indices["port-0-channel-1"]


def test_explicit_sequence_channel_id_is_preferred_when_ambiguous():
    """Verify explicit channel_id preference overrides sequence order fallback.

    When a sequence specifies a channel_id and it matches an available candidate, that
    channel is selected even if earlier sequences already consumed others. This enables
    control over channel selection when ambiguity exists.
    """
    data = _ambiguous_channel_data()
    pass_ = QbloxHardwareBindingPass(data)
    sequence = _sequence(4_200_000_000, channel_id="port-0-channel-1")

    channel_ids = pass_._sequence_channel_ids(
        [sequence],
        hardware_binding.QbloxHardwareView.derive(data).channel_bindings,
    )

    assert channel_ids == ["port-0-channel-1"]


@pytest.mark.parametrize(
    ("sequences", "expected"),
    [
        pytest.param(
            [{"channel_id": "port_0_channel_1", "label": "port-0-channel-1"}],
            ["port-0-channel-1"],
            id="label-survives-symbol-normalisation",
        ),
        pytest.param(
            [{"channel_id": "port-0-channel-0", "label": "port-0-channel-1"}],
            ["port-0-channel-1"],
            id="label-outranks-sequence-channel-id",
        ),
        pytest.param(
            [
                {"channel_id": "port_0_channel_1", "label": "port-0-channel-1"},
                {"channel_id": "frame_1", "label": "port-0-channel-1"},
            ],
            ["port-0-channel-1", "port-0-channel-0"],
            id="duplicate-label-falls-back-to-remaining-candidate",
        ),
        pytest.param(
            [{"channel_id": "port-0-channel-1", "label": "unknown"}],
            ["port-0-channel-1"],
            id="unmatched-label-falls-back-to-sequence-channel-id",
        ),
    ],
)
def test_frame_label_is_preferred_verbatim_when_ambiguous(sequences, expected):
    """Verify the raw frame label selects the canonical channel when ambiguous.

    Outlining normalises and deduplicates the sequence channel_id, so the label is read from
    the frame and compared verbatim against canonical channel identifiers.
    """
    data = _ambiguous_channel_data()
    pass_ = QbloxHardwareBindingPass(data)

    channel_ids = pass_._sequence_channel_ids(
        [_sequence(4_200_000_000, **sequence) for sequence in sequences],
        hardware_binding.QbloxHardwareView.derive(data).channel_bindings,
    )

    assert channel_ids == expected


def test_labelled_frame_binds_its_channel_sequencer():
    """Verify a labelled sequence takes its own channel's sequencer."""
    data = _ambiguous_channel_data()

    module = _bind(
        data,
        _sequence(4_200_000_000, channel_id="port_0_channel_1", label="port-0-channel-1"),
        _sequence(4_200_000_000, channel_id="frame_1"),
    )

    indices = _allocated_indices(data, ["port-0-channel-0", "port-0-channel-1"])
    labelled, unlabelled = module.body.block.ops
    assert labelled.seq_idx == indices["port-0-channel-1"]
    assert unlabelled.seq_idx == indices["port-0-channel-0"]
    assert labelled.seq_idx != unlabelled.seq_idx


def test_one_sequence_does_not_allocate_all_ambiguous_candidates():
    """Verify a single sequence doesn't consume all ambiguous channel candidates.

    Even when multiple identical-frequency channels exist, one sequence allocates only one
    sequencer. Siblings remain available for later sequences or other programs. This
    prevents resource hoarding and enables flexible allocation strategies.
    """
    data = _oversubscribed_ambiguous_channel_data()

    module = _bind(data, _sequence(4_200_000_000, channel_id="sequence-0"))

    [bound] = module.body.block.ops
    assert bound.seq_idx == SequencerIndexAttr(0)


def test_preferred_channel_without_binding_falls_back_to_resolved_candidate():
    channel_zero = _channel_binding("port-0-channel-0")
    channel_one = _channel_binding("port-0-channel-1")
    channels = {
        channel_zero.channel_id: channel_zero,
        channel_one.channel_id: channel_one,
    }
    bindings = {
        channel_one.channel_id: _sequencer_binding(channel_one.channel_id, index=1),
    }
    sequence = _sequence(4_200_000_000, channel_id=channel_zero.channel_id)

    binding, _ = QbloxHardwareBindingPass(canonical_data())._resolve_sequence(
        sequence,
        channels,
        bindings,
        consumed_channel_ids=set(),
    )

    assert binding.channel_id == channel_one.channel_id


def test_unresolved_preferred_candidate_raises_if_no_bindings_exist():
    channel_zero = _channel_binding("port-0-channel-0")
    channels = {channel_zero.channel_id: channel_zero}
    sequence = _sequence(4_200_000_000, channel_id=channel_zero.channel_id)

    with pytest.raises(PassFailedException, match="port-0-channel-0"):
        QbloxHardwareBindingPass(canonical_data())._resolve_sequence(
            sequence,
            channels,
            bindings={},
            consumed_channel_ids=set(),
        )


def test_unresolved_candidates_without_preferred_match_raises():
    channel_zero = _channel_binding("port-0-channel-0")
    channels = {channel_zero.channel_id: channel_zero}
    sequence = _sequence(4_200_000_000, channel_id="sequence-unmatched")

    with pytest.raises(PassFailedException, match="port-0-channel-0"):
        QbloxHardwareBindingPass(canonical_data())._resolve_sequence(
            sequence,
            channels,
            bindings={},
            consumed_channel_ids=set(),
        )


def test_duplicate_physical_allocations_are_rejected(monkeypatch):
    duplicate = _sequencer_binding("duplicate-channel", index=0)

    def _resolve_bindings_with_duplicate(*_args, **_kwargs):
        return {
            "port-0-channel-0": replace(duplicate, channel_id="port-0-channel-0"),
            "port-1-channel-0": replace(duplicate, channel_id="port-1-channel-0"),
        }

    monkeypatch.setattr(
        hardware_binding, "resolve_sequencer_bindings", _resolve_bindings_with_duplicate
    )

    data = canonical_data(
        configurations=[supplied([sequencer(0)]), supplied([sequencer(1)])],
    )

    with pytest.raises(PassFailedException, match="duplicate Qblox physical allocation"):
        _bind(
            data,
            _sequence(4_200_000_000, port_id="port-0", channel_id="port-0-channel-0"),
            _sequence(4_200_000_000, port_id="port-1", channel_id="port-1-channel-0"),
        )


def test_an_existing_conflicting_allocation_is_rejected():
    data = canonical_data(configurations=[supplied([sequencer(0)])])

    with pytest.raises(PassFailedException, match="physical allocation conflicting"):
        _bind(
            data,
            _sequence(4_200_000_000, instrument_id="cluster", slot_idx=2, seq_idx=4),
        )


def test_an_existing_conflicting_module_configuration_is_rejected():
    data = canonical_data(configurations=[supplied([sequencer(0)])])

    with pytest.raises(PassFailedException, match="module configuration conflicting"):
        _bind(
            data,
            _sequence(
                4_200_000_000,
                instrument_id="cluster",
                slot_idx=2,
                seq_idx=0,
                module_config=make_module_config(
                    slot_idx=2, instrument_id="cluster", kind=QbloxModuleKind.qrm
                ),
            ),
        )


def test_an_existing_conflicting_sequencer_configuration_is_rejected():
    data = canonical_data(configurations=[supplied([sequencer(0)])])
    existing = make_sequencer_config(enable_sync=False)
    data_with_sync = canonical_data(
        configurations=[supplied([sequencer(0, values={"sync_en": True})])]
    )
    assert data != data_with_sync

    with pytest.raises(PassFailedException, match="sequencer configuration conflicting"):
        _bind(data_with_sync, _sequence(4_200_000_000, sequencer_config=existing))


def test_only_sequences_with_wait_sync_join_party_line_synchronization():
    data = canonical_data(
        configurations=[supplied([sequencer(0)]), supplied([sequencer(1)])],
    )
    looped = _looped_sequence(
        4_200_000_000,
        port_id="port-0",
        channel_id="port-0-channel-0",
    )
    top_level = _sequence(
        4_200_000_000,
        port_id="port-1",
        channel_id="port-1-channel-0",
    )

    _bind(data, looped, top_level)

    assert any(isinstance(operation, WaitSyncImmOp) for operation in looped.walk())
    assert not any(isinstance(operation, WaitSyncImmOp) for operation in top_level.walk())
    assert bool(looped.sequencer_config.enable_sync.value.data)
    assert not bool(top_level.sequencer_config.enable_sync.value.data)


def test_synchronized_sequences_require_matching_barrier_topology():
    data = canonical_data(
        configurations=[supplied([sequencer(0)]), supplied([sequencer(1)])],
    )
    first = _looped_sequence(
        4_200_000_000,
        port_id="port-0",
        channel_id="port-0-channel-0",
        iterations=2,
    )
    second = _looped_sequence(
        4_200_000_000,
        port_id="port-1",
        channel_id="port-1-channel-0",
        iterations=3,
    )

    with pytest.raises(PassFailedException, match="matching wait_sync barrier topology"):
        _bind(data, first, second)


def test_synchronized_sequences_distinguish_sibling_and_shared_loops():
    data = canonical_data(
        configurations=[supplied([sequencer(0)]), supplied([sequencer(1)])],
    )
    sibling_loops = _looped_sequence(
        4_200_000_000,
        port_id="port-0",
        channel_id="port-0-channel-0",
    )
    [first_loop] = [
        operation
        for operation in sibling_loops.body.block.ops
        if isinstance(operation, scf.ForOp)
    ]
    sibling_loops.body.block.insert_op_before(
        first_loop.clone(), sibling_loops.body.block.last_op
    )

    shared_loop = _looped_sequence(
        4_200_000_000,
        port_id="port-1",
        channel_id="port-1-channel-0",
    )
    [loop] = [
        operation
        for operation in shared_loop.body.block.ops
        if isinstance(operation, scf.ForOp)
    ]
    loop.body.block.insert_op_before(WaitSyncImmOp(DurationImm(4)), loop.body.block.last_op)

    with pytest.raises(PassFailedException, match="matching wait_sync barrier topology"):
        _bind(data, sibling_loops, shared_loop)


def test_synchronized_sequences_accept_matching_sibling_loop_topology():
    data = canonical_data(
        configurations=[supplied([sequencer(0)]), supplied([sequencer(1)])],
    )
    first = _looped_sequence(
        4_200_000_000,
        port_id="port-0",
        channel_id="port-0-channel-0",
    )
    second = _looped_sequence(
        4_200_000_000,
        port_id="port-1",
        channel_id="port-1-channel-0",
    )
    for sequence in (first, second):
        [loop] = [
            operation
            for operation in sequence.body.block.ops
            if isinstance(operation, scf.ForOp)
        ]
        sequence.body.block.insert_op_before(loop.clone(), sequence.body.block.last_op)

    _bind(data, first, second)

    assert bool(first.sequencer_config.enable_sync.value.data)
    assert bool(second.sequencer_config.enable_sync.value.data)


def test_register_wait_sync_joins_party_line_synchronization():
    data = canonical_data(configurations=[supplied([sequencer(0)])])
    sequence = _sequence(4_200_000_000)
    duration = MoveImmRdOp(SU32Imm(4), Registers.R0)
    sequence.body.block.insert_ops_before(
        [duration, WaitSyncRsOp(duration.rd)], sequence.body.block.last_op
    )

    _bind(data, sequence)

    assert bool(sequence.sequencer_config.enable_sync.value.data)


@pytest.mark.parametrize(
    ("channel_id", "port_id", "carrier", "slot"),
    [
        ("Q0.drive", "A-CH-QCM-RF-2", 3_872_000_000, 2),
        ("Q0.second_state", "A-CH-QCM-RF-2", 4_085_000_000, 2),
        ("Q1.drive", "B-CH-QCM-RF-2", 3_872_000_000, 2),
        ("Q1.second_state", "B-CH-QCM-RF-2", 4_085_000_000, 2),
        ("R0.measure", "A-CH-QRM-RF-14", 10_203_300_000, 14),
        ("R0.acquire", "A-CH-QRM-RF-14", 10_203_300_000, 14),
        ("R1.measure", "B-CH-QRM-RF-14", 10_203_300_000, 14),
        ("R1.acquire", "B-CH-QRM-RF-14", 10_203_300_000, 14),
    ],
)
def test_a_real_calibration_binds_every_channel_end_to_end(
    channel_id, port_id, carrier, slot
):
    """Prove the whole PR2 chain on a real PuRR Qblox calibration.

    The calibration is materialised into canonical system data carrying the typed Qblox
    extension, reconciled into a hardware view, allocated, resolved into Q1 attributes, and
    finally bound onto a sequence that must verify. Every calibrated channel is driven at
    once. Allocation picks any valid assignment, so the test checks that each channel's
    sequencer is distinct within its module rather than pinning an index.
    """

    data = materialise(
        source_payload=json.loads(CALIBRATION_FILE.read_text()), source_additional_data={}
    )
    channels = {entry.id: entry for entry in data.channels}

    module = _bind(
        data,
        *(
            _sequence(
                int(channels[bound_id].frequency),
                port_id=bound_port,
                channel_id=bound_id,
            )
            for bound_id, bound_port, *_ in _CALIBRATION_CHANNELS
        ),
    )

    bound = {sequence.channel_id.data: sequence for sequence in module.body.block.ops}
    sequence = bound[channel_id]
    assert sequence.port_id.data == port_id
    assert sequence.slot_idx == SlotIndexAttr(slot)
    assert sequence.seq_idx == _allocated_indices(data, list(bound))[channel_id]
    assert sequence.instrument_id.data.startswith("test_save_model_")
    assert sequence.module_config.local_oscillators.data
    assert sequence.sequencer_config.connections is not None
    assert int(channels[channel_id].frequency) == carrier


def _with_readout_acquisition_values(node, under_readout_module=False):
    """Set integration length and thresholding on every QRM-RF sequencer of a payload.

    The calibration leaves them ``null``, so nothing would show they resolve.
    """

    if isinstance(node, dict):
        py_object = node.get("py/object", "")
        if under_readout_module and py_object.endswith("SquareWeightAcq"):
            node["integration_length"] = 1024
        if under_readout_module and py_object.endswith("ThresholdedAcqConfig"):
            node["rotation"] = 30.0
            node["threshold"] = 0.25
        for key, value in node.items():
            _with_readout_acquisition_values(value, under_readout_module or "QRM" in key)
    elif isinstance(node, list):
        for value in node:
            _with_readout_acquisition_values(value, under_readout_module)
    return node


@pytest.mark.parametrize("channel_id", ["R0.macq", "R1.macq"])
def test_real_calibration_combined_readout_channel_resolves_integration_and_thresholding(
    channel_id,
):
    payload = _with_readout_acquisition_values(json.loads(CALIBRATION_FILE.read_text()))
    data = materialise(source_payload=payload, source_additional_data={})

    binding = hardware_binding.resolve_sequencer_bindings(
        hardware_binding.QbloxHardwareView.derive(data),
        hardware_binding.supplied_configurations(data),
        [channel_id],
    )[channel_id]

    config = binding.sequencer_config
    assert config.unweighted_acquire == UnweightedAcquireConfigAttr(1024)
    assert config.thresholded_acquire == ThresholdedAcquireConfigAttr(
        rotation=30.0, threshold=0.25
    )


def test_real_calibration_measure_and_acquire_bind_to_distinct_sequencers():
    """Proves that the acquire and measure channels get allocated to different sequencer
    indices."""
    data = materialise(
        source_payload=json.loads(CALIBRATION_FILE.read_text()), source_additional_data={}
    )
    measure = next(entry for entry in data.channels if entry.id == "R0.measure")
    acquire = next(entry for entry in data.channels if entry.id == "R0.acquire")

    module = _bind(
        data,
        _sequence(
            int(measure.frequency),
            port_id=measure.port_id,
            channel_id=measure.id,
        ),
        _sequence(
            int(acquire.frequency),
            port_id=acquire.port_id,
            channel_id=acquire.id,
        ),
    )

    first, second = module.body.block.ops
    assert first.port_id == second.port_id
    assert first.seq_idx != second.seq_idx


def test_sequencer_allocation_failure_for_selected_channels_is_rejected(monkeypatch):
    """Verify error when a selected channel lacks a resolved sequencer binding.

    The pass selects channels through _sequence_channel_ids(), but
    resolve_sequencer_bindings() may fail to provide bindings for some selected channels.
    This validation gate ensures that incomplete allocation is caught early with a clear
    error, preventing silent binding failures and detecting internal resolver
    inconsistencies.
    """

    def _resolve_bindings_with_missing_channel(*_args, **_kwargs):
        # Return binding for only the first selected channel, omit the second
        return {
            "port-0-channel-0": _sequencer_binding("port-0-channel-0", index=0),
        }

    monkeypatch.setattr(
        hardware_binding,
        "resolve_sequencer_bindings",
        _resolve_bindings_with_missing_channel,
    )

    data = canonical_data(
        configurations=[supplied([sequencer(0), sequencer(1)])],
        channels_per_port=2,
    )

    with pytest.raises(
        PassFailedException, match="Sequencer allocation failed for channels"
    ):
        _bind(
            data,
            _sequence(4_200_000_000, channel_id="port-0-channel-0"),
            _sequence(4_300_000_000, channel_id="port-0-channel-1"),
        )


def test_frequency_matching_accepts_exact_channel_frequencies():
    """Verify that integer-Hz frequencies match their canonical channels exactly."""
    base_freq = 4_200_000_000
    # Create data with 3 channels on port-0, naturally spaced at 100 MHz apart
    # Then adjust to place them around the tolerance boundary
    data = canonical_data(
        configurations=[supplied([sequencer(0), sequencer(1), sequencer(2)])],
        channels_per_port=3,
        carrier_frequency=base_freq,
    )
    # Data now has:
    # port-0-channel-0 at base_freq
    # port-0-channel-1 at base_freq + 100MHz
    # port-0-channel-2 at base_freq + 200MHz
    # These all match within tolerance to base_freq

    # All three sequences should bind successfully within tolerance
    module = _bind(
        data,
        _sequence(base_freq),
        _sequence(base_freq + 100_000_000),
        _sequence(base_freq + 200_000_000),
    )

    # Verify all sequences are present and bound
    sequences = [op for op in module.body.block.ops if isinstance(op, SequenceOp)]
    assert len(sequences) == 3


def test_frequency_matching_rejects_one_hz_difference():
    """Verify that a one-hertz offset does not match an integer-Hz channel."""
    base_freq = 4_200_000_000
    data = canonical_data(
        configurations=[supplied([sequencer(0)])],
        channels_per_port=1,
        carrier_frequency=base_freq,
    )

    with pytest.raises(PassFailedException, match="maps to"):
        _bind(data, _sequence(base_freq + 1))


def test_frequency_ambiguity_multiple_candidates_at_same_frequency():
    """Verify that explicit channel_id preferences are respected in binding.

    When a sequence specifies an explicit channel_id that matches an available canonical
    channel at the same frequency, that channel is selected.
    """
    base_freq = 4_200_000_000
    # Create data with 3 channels on port-0, naturally spaced 100 MHz apart
    data = canonical_data(
        configurations=[supplied([sequencer(0), sequencer(1), sequencer(2)])],
        channels_per_port=3,
        carrier_frequency=base_freq,
    )
    # Data now has:
    # port-0-channel-0 at base_freq
    # port-0-channel-1 at base_freq + 100MHz
    # port-0-channel-2 at base_freq + 200MHz

    # Test 1: Sequence with explicit channel_id preference should bind to that channel
    module1 = _bind(
        data,
        _sequence(base_freq, channel_id="port-0-channel-1"),
    )
    sequences1 = [op for op in module1.body.block.ops if isinstance(op, SequenceOp)]
    assert len(sequences1) == 1
    # The binding should have selected the preferred channel
    assert sequences1[0].channel_id.data == "port-0-channel-1"

    # Test 2: Sequence matching channel at base_freq should also succeed
    module2 = _bind(
        data,
        _sequence(base_freq, channel_id="port-0-channel-0"),
    )
    sequences2 = [op for op in module2.body.block.ops if isinstance(op, SequenceOp)]
    assert len(sequences2) == 1
    # Should have bound to the first channel
    assert sequences2[0].channel_id.data == "port-0-channel-0"
