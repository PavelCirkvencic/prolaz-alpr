"""Jedinični testovi praćenja putanja, kraja epizode i ponovnog naoružavanja (TRACK-002..004, 010, 011, 013)."""

from __future__ import annotations

from prolaz.domain.clock import FakeClock
from prolaz.domain.episodes import EpisodeManager, make_episode_key
from prolaz.domain.models import Direction, PlateObservation
from prolaz.vision.tracking import PlateTracker


def _obs(fid: int, clk: FakeClock, bbox: tuple[int, int, int, int], key: str = "ZG1234AB", epoch: str = "ep-1") -> PlateObservation:
    return PlateObservation(
        observation_id=f"o-{fid}-{bbox[0]}",
        source_id="cam:0",
        source_epoch=epoch,
        frame_id=fid,
        captured_monotonic_ns=clk.monotonic_ns(),
        captured_utc_ms=clk.utc_ms(),
        bbox_xyxy=bbox,
        detection_score=0.9,
        raw_text=key,
        normalized_key=key,
        profile="HR_DEMO",
        ocr_score=0.95,
        char_scores=(0.95,) * len(key),
        valid_format=True,
    )


def test_tracker_never_merges_two_physical_plates_with_same_text_and_prunes_after_1000ms() -> None:
    clk = FakeClock()
    tracker = PlateTracker(iou_threshold=0.30, track_lost_ms=1000)

    # Dvije fizičke tablice s ISTIM OCR tekstom na suprotnim stranama kadra -> dva odvojena track_id i ambiguous=True
    o_left = _obs(1, clk, (20, 100, 180, 150), key="ZG1234AB")
    o_right = _obs(1, clk, (420, 100, 580, 150), key="ZG1234AB")
    r1 = tracker.update([o_left, o_right], source_epoch="ep-1", now_monotonic_ns=clk.monotonic_ns())
    assert r1.ambiguous is True
    tids = [tid for tid, _ in r1.assignments]
    assert len(set(tids)) == 2

    # Nakon 999 ms praznih kadrova putanje su još žive; na 1000 ms su zatvorene
    clk.advance_ms(999)
    r_still = tracker.update([], source_epoch="ep-1", now_monotonic_ns=clk.monotonic_ns())
    assert len(r_still.active_tracks) == 2

    clk.advance_ms(1)
    r_lost = tracker.update([], source_epoch="ep-1", now_monotonic_ns=clk.monotonic_ns())
    assert len(r_lost.active_tracks) == 0
    assert set(r_lost.closed_track_ids) == set(tids)

    # Ponovna pojava stvara NOVI track_id (nikad reciklirani)
    clk.advance_ms(200)
    r_new = tracker.update([_obs(2, clk, (20, 100, 180, 150))], source_epoch="ep-1", now_monotonic_ns=clk.monotonic_ns())
    new_tid = r_new.assignments[0][0]
    assert new_tid not in tids


def test_episode_holding_plate_15s_does_not_retrigger_and_disappear_plus_cooldown_rearms() -> None:
    clk = FakeClock()
    em = EpisodeManager(cooldown_ms=5000)

    # Prva odluka za track 1
    chk1 = em.check_rearm(
        source_epoch="ep-1", track_id=1, namespace="HR_DEMO", plate_key="ZG1234AB",
        direction=Direction.ENTRY, now_monotonic_ns=clk.monotonic_ns(), barrier_cycle_active=False,
    )
    assert chk1.allowed_to_decide is True
    assert chk1.episode_key == make_episode_key("ep-1", 1, Direction.ENTRY)
    em.record_decision(
        episode_key=chk1.episode_key, track_id=1, namespace="HR_DEMO", plate_key="ZG1234AB",
        direction=Direction.ENTRY, decided_monotonic_ns=clk.monotonic_ns(),
    )

    # Drži istu tablicu 15 sekundi pred kamerom (track 1 ostaje aktivan) -> cooldown od 5 s je prošao,
    # ali ista epizoda NE SMIJE ponovno otvoriti rampu!
    clk.advance_ms(15_000)
    chk_held = em.check_rearm(
        source_epoch="ep-1", track_id=1, namespace="HR_DEMO", plate_key="ZG1234AB",
        direction=Direction.ENTRY, now_monotonic_ns=clk.monotonic_ns(), barrier_cycle_active=False,
    )
    assert chk_held.allowed_to_decide is False
    assert chk_held.reason_code == "EPISODE_ALREADY_DECIDED"

    # Sada tablica nestane (track 1 zatvoren), ali je novi ciklus 2 s nakon zadnje odluke -> testiraj svježu epizodu + cooldown
    clk2 = FakeClock()
    em2 = EpisodeManager(cooldown_ms=5000)
    c_init = em2.check_rearm(
        source_epoch="ep-1", track_id=10, namespace="HR_DEMO", plate_key="ST4821KM",
        direction=Direction.ENTRY, now_monotonic_ns=clk2.monotonic_ns(), barrier_cycle_active=False,
    )
    em2.record_decision(
        episode_key=c_init.episode_key, track_id=10, namespace="HR_DEMO", plate_key="ST4821KM",
        direction=Direction.ENTRY, decided_monotonic_ns=clk2.monotonic_ns(),
    )
    clk2.advance_ms(1500)
    em2.on_tracks_closed([10])

    # Novi track 11 nakon 1.5 s: cooldown 5 s još traje -> zabranjeno
    c_cool = em2.check_rearm(
        source_epoch="ep-1", track_id=11, namespace="HR_DEMO", plate_key="ST4821KM",
        direction=Direction.ENTRY, now_monotonic_ns=clk2.monotonic_ns(), barrier_cycle_active=False,
    )
    assert c_cool.allowed_to_decide is False and c_cool.reason_code == "COOLDOWN_ACTIVE"

    # Nakon ukupno 5.5 s, ako je rampa još aktivna -> BARRIER_CYCLE_ACTIVE
    clk2.advance_ms(4000)
    c_busy = em2.check_rearm(
        source_epoch="ep-1", track_id=11, namespace="HR_DEMO", plate_key="ST4821KM",
        direction=Direction.ENTRY, now_monotonic_ns=clk2.monotonic_ns(), barrier_cycle_active=True,
    )
    assert c_busy.allowed_to_decide is False and c_busy.reason_code == "BARRIER_CYCLE_ACTIVE"

    # Kad je ciklus rampe završen, nova epizoda je dopuštena!
    c_rearm = em2.check_rearm(
        source_epoch="ep-1", track_id=11, namespace="HR_DEMO", plate_key="ST4821KM",
        direction=Direction.ENTRY, now_monotonic_ns=clk2.monotonic_ns(), barrier_cycle_active=False,
    )
    assert c_rearm.allowed_to_decide is True
    assert c_rearm.episode_key != c_init.episode_key
