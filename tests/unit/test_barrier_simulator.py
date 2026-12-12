"""Jedinični testovi simulatora rampe bez stvarnog čekanja (BARRIER-001..005, BARRIER-009)."""

from __future__ import annotations

from prolaz.barrier.interface import BarrierAckStatus, BarrierEvent
from prolaz.barrier.simulator import BarrierSimulator, VirtualTimerScheduler
from prolaz.domain.clock import FakeClock
from prolaz.domain.models import BarrierState


def test_barrier_state_transitions_and_passage_timeout_no_passage() -> None:
    clk = FakeClock()
    sched = VirtualTimerScheduler(clock=clk)
    sim = BarrierSimulator(opening_ms=800, passage_timeout_ms=10_000, closing_ms=800, scheduler=sched, clock=clk)

    events: list[BarrierEvent] = []
    sim.add_listener(events.append)

    assert sim.state == BarrierState.CLOSED
    res = sim.open("cmd-1")
    assert res.ack_status == BarrierAckStatus.ACCEPTED
    assert sim.state == BarrierState.OPENING

    # T-11: Ponovljeni open s ISTIM ID-om ne pokreće drugi ciklus!
    res_dup = sim.open("cmd-1")
    assert res_dup.ack_status == BarrierAckStatus.DUPLICATE_IGNORED
    assert sim.cycles_started == 1

    # Novi ID dok je rampa u tijeku -> BUSY
    res_busy = sim.open("cmd-2")
    assert res_busy.ack_status == BarrierAckStatus.BUSY
    assert sim.cycles_started == 1

    # Nakon 800 ms -> OPEN + OPEN_ACK
    sched.advance_ms(800)
    assert sim.state == BarrierState.OPEN
    assert any(e.event_type == "OPEN_ACK" and e.command_id == "cmd-1" for e in events)

    # Nakon 10 000 ms bez potvrde prolaska -> NO_PASSAGE + CLOSING
    sched.advance_ms(10_000)
    assert sim.state == BarrierState.CLOSING
    assert any(e.event_type == "NO_PASSAGE" and e.command_id == "cmd-1" for e in events)

    # Nakon 800 ms -> CLOSED + CYCLE_COMPLETED
    sched.advance_ms(800)
    assert sim.state == BarrierState.CLOSED
    assert sim.active_command_id is None
    assert any(e.event_type == "CYCLE_COMPLETED" and e.command_id == "cmd-1" for e in events)

    # Redoslijed STATE_CHANGED stanja
    states = [e.state for e in events if e.event_type == "STATE_CHANGED"]
    assert states == [
        BarrierState.OPENING,
        BarrierState.OPEN,
        BarrierState.CLOSING,
        BarrierState.CLOSED,
    ]


def test_barrier_passage_confirmed_closes_early_and_fault_reset() -> None:
    clk = FakeClock()
    sched = VirtualTimerScheduler(clock=clk)
    sim = BarrierSimulator(opening_ms=800, passage_timeout_ms=10_000, closing_ms=800, scheduler=sched, clock=clk)
    events: list[BarrierEvent] = []
    sim.add_listener(events.append)

    sim.open("cmd-pass")
    sched.advance_ms(800)
    assert sim.state == BarrierState.OPEN

    # Krivi ID ne zatvara rampu
    assert sim.notify_passage_confirmed("cmd-wrong") is False
    assert sim.state == BarrierState.OPEN

    # Ispravan ID zatvara rampu bez NO_PASSAGE
    assert sim.notify_passage_confirmed("cmd-pass") is True
    assert sim.state == BarrierState.CLOSING
    sched.advance_ms(800)
    assert sim.state == BarrierState.CLOSED
    assert not any(e.event_type == "NO_PASSAGE" for e in events)

    # FAULT blokira nove OPEN naredbe sve do eksplicitnog reset_simulation()
    sim.trigger_fault("Simulirani prekid napajanja")
    assert sim.state == BarrierState.FAULT
    f_res = sim.open("cmd-during-fault")
    assert f_res.ack_status == BarrierAckStatus.FAULT
    assert sim.cycles_started == 1

    sim.reset_simulation()
    assert sim.state == BarrierState.CLOSED
    ok_res = sim.open("cmd-after-reset")
    assert ok_res.ack_status == BarrierAckStatus.ACCEPTED
    assert sim.cycles_started == 2
