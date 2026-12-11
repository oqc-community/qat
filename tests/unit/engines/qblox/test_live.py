# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd

from types import SimpleNamespace

import pytest
from qblox_instruments import SequencerStates

from qat.engines.qblox import live
from qat.engines.qblox.live import QbloxLeafInstrument


class FakeSequencer:
    """Records the driver calls playback makes, in order, into a shared event log."""

    def __init__(self, name: str, events: list, armed_after_polls: int = 0):
        self.name = name
        self.events = events
        self.armed_after_polls = armed_after_polls
        self._sync_en = False
        self._armed = False
        self._polls = 0

    def sync_en(self, value: bool | None = None):
        if value is None:
            self.events.append(("read_sync_en", self.name))
            return self._sync_en
        self.events.append(("set_sync_en", self.name, value))
        self._sync_en = value

    def arm_sequencer(self):
        self.events.append(("arm", self.name))
        self._armed = True

    def get_sequencer_status(self):
        self._polls += 1
        armed = self._armed and self._polls > self.armed_after_polls
        state = SequencerStates.ARMED if armed else SequencerStates.IDLE
        self.events.append(("status", self.name, state))
        return SimpleNamespace(state=state)

    def start_sequencer(self):
        self.events.append(("start", self.name))

    def __str__(self):
        return self.name


def make_instrument(sequencers: list[FakeSequencer], **kwargs) -> QbloxLeafInstrument:
    instrument = QbloxLeafInstrument("test", "test", **kwargs)
    instrument._timeout_seconds = 60
    # Drive channel names, so playback doesn't wait for acquisitions.
    instrument._id2seq.update({f"{seq.name}.drive": seq for seq in sequencers})
    return instrument


def indices(events: list, kind: str) -> list[int]:
    return [i for i, event in enumerate(events) if event[0] == kind]


class TestPlaybackWaitsBeforeStarting:
    def test_sync_en_is_confirmed_before_any_sequencer_is_armed(self):
        events = []
        instrument = make_instrument([FakeSequencer(n, events) for n in ("a", "b")])

        instrument.playback()

        assert max(indices(events, "read_sync_en")) < min(indices(events, "arm"))
        assert len(indices(events, "read_sync_en")) == 2

    def test_no_sequencer_starts_until_every_sequencer_is_armed(self):
        events = []
        instrument = make_instrument(
            [FakeSequencer("a", events), FakeSequencer("b", events, armed_after_polls=3)]
        )

        instrument.playback()

        last_armed_report = max(
            i
            for i, event in enumerate(events)
            if event[0] == "status" and event[2] == SequencerStates.ARMED
        )
        assert last_armed_report < min(indices(events, "start"))
        assert len(indices(events, "start")) == 2

    def test_raises_and_does_not_start_if_never_armed(self):
        events = []
        never_armed = FakeSequencer("b", events, armed_after_polls=10**9)
        instrument = make_instrument(
            [FakeSequencer("a", events), never_armed], arm_timeout_seconds=0.01
        )

        with pytest.raises(TimeoutError, match="was not ARMED"):
            instrument.playback()

        assert indices(events, "start") == []
        assert ("set_sync_en", "b", False) in events  # clean-up still runs

    def test_raises_and_does_not_arm_if_sync_en_not_applied(self, mocker):
        events = []
        stuck = FakeSequencer("b", events)
        mocker.patch.object(stuck, "sync_en", side_effect=lambda value=None: False)
        instrument = make_instrument([FakeSequencer("a", events), stuck])

        with pytest.raises(RuntimeError, match="sync_en was not applied"):
            instrument.playback()

        assert indices(events, "arm") == []
        assert indices(events, "start") == []


class TestWaitForState:
    def test_timings_default_and_are_configurable(self):
        default = QbloxLeafInstrument("test", "test")
        assert default.arm_timeout_seconds == 5.0
        assert default.poll_interval_seconds == 0.005

        custom = QbloxLeafInstrument(
            "test", "test", arm_timeout_seconds=1.5, poll_interval_seconds=0.1
        )
        assert custom.arm_timeout_seconds == 1.5
        assert custom.poll_interval_seconds == 0.1

    def test_pauses_only_after_a_check_that_misses(self, mocker):
        sleep = mocker.patch.object(live.time, "sleep")
        events = []
        instrument = make_instrument(
            [FakeSequencer("a", events), FakeSequencer("b", events, armed_after_polls=2)],
            poll_interval_seconds=0.25,
        )
        for sequencer in instrument.id2seq.values():
            sequencer.arm_sequencer()

        instrument._wait_for_state(SequencerStates.ARMED, timeout_seconds=1)

        assert sleep.call_count == 2
        sleep.assert_called_with(0.25)

    def test_waits_for_the_requested_state(self):
        events = []
        instrument = make_instrument([FakeSequencer("a", events)])

        with pytest.raises(TimeoutError, match="a was not ARMED within 0.01 s"):
            instrument._wait_for_state(SequencerStates.ARMED, timeout_seconds=0.01)

        instrument._wait_for_state(SequencerStates.IDLE, timeout_seconds=0.01)
