"""Jedinični testovi vremenskog konsenzusa (T-04, T-05, T-06) s FakeClockom (TRACK-005..009, 012)."""

from __future__ import annotations

from prolaz.config import ConsensusConfig
from prolaz.domain.clock import FakeClock
from prolaz.domain.consensus import TemporalConsensus
from prolaz.domain.models import AccessStatus, PlateObservation


def _obs(
    *,
    frame_id: int,
    clock: FakeClock,
    key: str | None = "ZG1234AB",
    raw: str | None = None,
    ocr_score: float | None = 0.95,
    char_scores: tuple[float, ...] | None = None,
    valid: bool = True,
    bbox: tuple[int, int, int, int] = (100, 100, 300, 160),
    epoch: str = "ep-1",
    profile: str = "HR_DEMO",
) -> PlateObservation:
    if raw is None:
        raw = key
    if char_scores is None and key is not None and ocr_score is not None:
        char_scores = tuple([ocr_score] * len(key))
    return PlateObservation(
        observation_id=f"obs-{epoch}-{frame_id}-{bbox[0]}",
        source_id="cam:0",
        source_epoch=epoch,
        frame_id=frame_id,
        captured_monotonic_ns=clock.monotonic_ns(),
        captured_utc_ms=clock.utc_ms(),
        bbox_xyxy=bbox,
        detection_score=0.90,
        raw_text=raw,
        normalized_key=key if valid else None,
        profile=profile,
        ocr_score=ocr_score,
        char_scores=char_scores,
        valid_format=valid,
        quality_flags=(),
    )


def _feed_sequence(
    cons: TemporalConsensus,
    clock: FakeClock,
    items: list[tuple[str | None, bool, float | None]],
    step_ms: int = 120,
    start_frame: int = 1,
):
    last_res = None
    for idx, (key, valid, score) in enumerate(items):
        if idx > 0:
            clock.advance_ms(step_ms)
        obs = _obs(frame_id=start_frame + idx, clock=clock, key=key, valid=valid, ocr_score=score)
        last_res = cons.update(
            [obs], source_epoch="ep-1", now_monotonic_ns=clock.monotonic_ns(), profile="HR_DEMO", direction="ENTRY"
        )
    return last_res


def test_t04_vote_ratios_5_5_5_6_5_7_6_8() -> None:
    cfg = ConsensusConfig()  # min_votes=5, max_samples=8, agreement=0.75, span=400ms, interval=100ms

    # 5/5 prolazi (span = 4 * 120 = 480 ms >= 400 ms, agreement = 1.0)
    clk = FakeClock()
    c1 = TemporalConsensus(cfg)
    r55 = _feed_sequence(c1, clk, [("ZG1234AB", True, 0.95)] * 5)
    assert r55.stable_reading is not None
    assert r55.stable_reading.normalized_key == "ZG1234AB"
    assert r55.stable_reading.votes == 5 and r55.stable_reading.window_size == 5

    # 5/6 prolazi (5/6 = 0.833 >= 0.75; 1 loš uzorak ostaje u nazivniku!)
    clk = FakeClock()
    c2 = TemporalConsensus(cfg)
    r56 = _feed_sequence(c2, clk, [("ZG1234AB", True, 0.95)] * 5 + [(None, False, None)])
    assert r56.stable_reading is not None
    assert r56.stable_reading.votes == 5 and r56.stable_reading.window_size == 6

    # 5/7 NE prolazi (5/7 = 0.714 < 0.75; 2 loša uzorka ostaju u nazivniku!)
    clk = FakeClock()
    c3 = TemporalConsensus(cfg)
    r57 = _feed_sequence(
        c3, clk, [("ZG1234AB", True, 0.95)] * 5 + [(None, False, None), ("ZG1234AB", True, 0.40)]
    )
    assert r57.stable_reading is None
    assert r57.window_size == 7 and r57.reason_code == "INSUFFICIENT_AGREEMENT"

    # 6/8 prolazi (6/8 = 0.75 >= 0.75)
    clk = FakeClock()
    c4 = TemporalConsensus(cfg)
    r68 = _feed_sequence(
        c4,
        clk,
        [("ZG1234AB", True, 0.95)] * 3 + [(None, False, None), (None, False, None)] + [("ZG1234AB", True, 0.95)] * 3,
    )
    assert r68.stable_reading is not None
    assert r68.stable_reading.votes == 6 and r68.stable_reading.window_size == 8


def test_t05_duplicate_frame_and_too_small_span_rejected() -> None:
    cfg = ConsensusConfig()
    clk = FakeClock()
    cons = TemporalConsensus(cfg)

    # 5 poziva s ISTIM frame_id=1 ne smije dati više od 1 glasa
    for _ in range(5):
        obs = _obs(frame_id=1, clock=clk)
        res = cons.update(
            [obs], source_epoch="ep-1", now_monotonic_ns=clk.monotonic_ns(), profile="HR_DEMO", direction="ENTRY"
        )
        clk.advance_ms(120)
    assert res.stable_reading is None
    assert res.leading_votes == 1

    # Premali raspon (span < 400 ms) s 5 različitih kadrova po 100 ms -> span = 400 ms prolazi, ali s min_interval=50 i 80 ms korakom span = 320 ms NE prolazi
    cfg_fast_int = ConsensusConfig(minimum_sample_interval_ms=50, minimum_span_ms=400)
    clk2 = FakeClock()
    cons2 = TemporalConsensus(cfg_fast_int)
    res2 = _feed_sequence(cons2, clk2, [("ST4821KM", True, 0.95)] * 5, step_ms=80)
    assert res2.stable_reading is None
    assert res2.reason_code == "INSUFFICIENT_TIME_SPAN"


def test_t06_stale_winner_and_ambiguous_two_plates_and_context_reset() -> None:
    cfg = ConsensusConfig()
    clk = FakeClock()
    cons = TemporalConsensus(cfg, max_observation_age_ms=500)

    # 5 valjanih glasova -> stabilno
    r_ok = _feed_sequence(cons, clk, [("ZG1234AB", True, 0.95)] * 5, step_ms=120)
    assert r_ok.stable_reading is not None

    # Napreduj 600 ms bez novog pobjedničkog glasa (samo loš uzorak) -> zadnji pobjednik je stariji od 500 ms!
    clk.advance_ms(600)
    bad = _obs(frame_id=99, clock=clk, key=None, valid=False, ocr_score=None)
    r_stale = cons.update(
        [bad], source_epoch="ep-1", now_monotonic_ns=clk.monotonic_ns(), profile="HR_DEMO", direction="ENTRY"
    )
    assert r_stale.stable_reading is None
    assert r_stale.reason_code == "STALE_WINNER_OBSERVATION"

    # Dvije tablice u istoj zoni -> AMBIGUOUS, bez stable_readinga
    clk2 = FakeClock()
    cons2 = TemporalConsensus(cfg)
    o1 = _obs(frame_id=1, clock=clk2, key="ZG1234AB", bbox=(50, 100, 250, 160))
    o2 = _obs(frame_id=1, clock=clk2, key="ST4821KM", bbox=(350, 100, 550, 160))
    r_amb = cons2.update(
        [o1, o2], source_epoch="ep-1", now_monotonic_ns=clk2.monotonic_ns(), profile="HR_DEMO", direction="ENTRY"
    )
    assert r_amb.status == AccessStatus.AMBIGUOUS
    assert r_amb.stable_reading is None

    # Policy reset poništava glasove da stari stabilni tekst ne preživi deaktivaciju
    cons.clear_votes_for_policy_change("DEACTIVATE")
    assert cons.reset_count >= 1
    clk.advance_ms(120)
    o_after = _obs(frame_id=100, clock=clk, key="ZG1234AB")
    r_after = cons.update(
        [o_after], source_epoch="ep-1", now_monotonic_ns=clk.monotonic_ns(), profile="HR_DEMO", direction="ENTRY"
    )
    assert r_after.stable_reading is None
    assert r_after.leading_votes == 1
