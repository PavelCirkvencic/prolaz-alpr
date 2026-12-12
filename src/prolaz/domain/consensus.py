"""Vremenska potvrda (konsenzus) cijelog teksta po putanji (TRACK-005..009, SDD §11.3)."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

from prolaz.config import ConsensusConfig
from prolaz.domain.models import AccessStatus, PlateObservation
from prolaz.vision.tracking import PlateTracker, TrackingFrameResult


@dataclass(frozen=True)
class ConsensusSample:
    """Jedan uzorak iz jednog jedinstvenog kadra u prozoru putanje (uključujući neuspjele OCR uzorke)."""

    source_epoch: str
    frame_id: int
    captured_monotonic_ns: int
    captured_utc_ms: int
    acceptable: bool
    normalized_key: str | None
    profile: str
    observation: PlateObservation
    reject_reason: str | None = None


@dataclass(frozen=True)
class StableReading:
    """Vremenski potvrđeno očitanje cijele oznake za jednu nedvosmislenu putanju."""

    source_id: str
    source_epoch: str
    track_id: int
    normalized_key: str
    profile: str
    votes: int
    window_size: int
    agreement_ratio: float
    span_ms: float
    last_observation: PlateObservation
    last_captured_monotonic_ns: int
    last_captured_utc_ms: int


@dataclass(frozen=True)
class ConsensusResult:
    """Ishod procjene jednog kadra kroz tracker i vremenski konsenzus."""

    status: AccessStatus
    stable_reading: StableReading | None
    leading_key: str | None
    leading_votes: int
    window_size: int
    agreement_ratio: float
    active_track_count: int
    closed_track_ids: tuple[int, ...]
    reason_code: str
    latest_observation: PlateObservation | None = None


class TemporalConsensus:
    """Vremenska potvrda po putanji s ograničenim prozorom i zaštitom od duplih kadrova.

    Pravila (SDD §11.3):
    - Najviše `max_samples` (8) različitih kadrova u prozoru `window_ms` (2000 ms).
    - Neuspjeli/nečitljivi OCR uzorci ostaju u nazivniku slaganja.
    - Isti `(source_epoch, frame_id)` broji se najviše jednom; razmak uzoraka >= `minimum_sample_interval_ms` (100 ms).
    - Stabilna oznaka zahtijeva:
        >= minimum_votes (5) istog cijelog teksta,
        >= minimum_agreement (0.75) svih uzoraka u prozoru,
        >= minimum_span_ms (400 ms) od prvog do zadnjeg pobjedničkog glasa,
        starost zadnjeg pobjedničkog glasa <= max_observation_age_ms (500 ms),
        jednu nedvosmislenu putanju bez konkurenta,
        isti profil i kontekst svih uzoraka.
    - Promjena izvora, epohe, ROI-a, profila, smjera ili dopuštenja poništava prikupljene glasove.
    """

    def __init__(
        self,
        config: ConsensusConfig,
        *,
        ocr_score_threshold: float = 0.85,
        char_min_score_threshold: float | None = 0.60,
        max_observation_age_ms: int = 500,
    ) -> None:
        self._cfg = config
        self._ocr_score_threshold = float(ocr_score_threshold)
        self._char_min_score_threshold = (
            float(char_min_score_threshold) if char_min_score_threshold is not None else None
        )
        self._max_age_ns = int(max_observation_age_ms) * 1_000_000
        self._window_ns = int(config.window_ms) * 1_000_000
        self._min_interval_ns = int(config.minimum_sample_interval_ms) * 1_000_000
        self._min_span_ns = int(config.minimum_span_ms) * 1_000_000

        self._tracker = PlateTracker(
            iou_threshold=config.tracker_iou_threshold,
            track_lost_ms=config.track_lost_ms,
        )
        self._windows: dict[int, deque[ConsensusSample]] = {}
        self._seen_frames_per_track: dict[int, set[tuple[str, int]]] = {}
        self._last_sample_ns_per_track: dict[int, int] = {}
        self._last_frame_id_per_track: dict[int, int] = {}
        self._context_signature: tuple[str, ...] | None = None
        self._reset_count: int = 0
        self._last_reset_reason: str | None = None

    @property
    def reset_count(self) -> int:
        return self._reset_count

    @property
    def last_reset_reason(self) -> str | None:
        return self._last_reset_reason

    def reset(self, reason: str, *, keep_tracks: bool = False) -> tuple[int, ...]:
        """Poništava prikupljene glasove pri promjeni konteksta (source/epoch/ROI/profile/direction/policy)."""
        self._windows.clear()
        self._seen_frames_per_track.clear()
        self._last_sample_ns_per_track.clear()
        self._last_frame_id_per_track.clear()
        self._reset_count += 1
        self._last_reset_reason = reason
        if keep_tracks:
            return ()
        return self._tracker.reset()

    def clear_votes_for_policy_change(self, reason: str = "POLICY_CHANGED") -> None:
        """Briše prikupljene glasove na izmjenu dopuštenja bez recikliranja aktivnog track_id-a (TRACK-009).

        Promjena revizije dopuštenja poništava prikupljene glasove da stari stabilni tekst ne
        preživi deaktivaciju, ali NE stvara novu fizičku epizodu za već odlučenu putanju.
        """
        self.reset(reason=reason, keep_tracks=True)

    def _is_observation_acceptable(self, obs: PlateObservation, expected_profile: str) -> tuple[bool, str | None]:
        if obs.profile != expected_profile:
            return False, "PROFILE_MISMATCH"
        if not obs.valid_format or not obs.normalized_key:
            return False, "INVALID_FORMAT"
        if obs.ocr_score is None:
            return False, "OCR_SCORE_MISSING"
        if obs.ocr_score < self._ocr_score_threshold:
            return False, "LOW_OCR_SCORE"
        if self._char_min_score_threshold is not None and obs.char_scores is not None:
            if obs.char_min_score is not None and obs.char_min_score < self._char_min_score_threshold:
                return False, "LOW_CHAR_MIN_SCORE"
        if "NO_AUTO_APPROVAL_MISSING_OCR_SCORE" in obs.quality_flags:
            return False, "OCR_SCORE_MISSING"
        return True, None

    def _prune_track_window(self, track_id: int, now_monotonic_ns: int) -> None:
        win = self._windows.get(track_id)
        if not win:
            return
        cutoff = now_monotonic_ns - self._window_ns
        while win and win[0].captured_monotonic_ns < cutoff:
            win.popleft()
        while len(win) > self._cfg.max_samples:
            win.popleft()
        # Zadržavamo samo identitete ograničenog prozora, a rastući frame_id
        # služi kao stalna zaštita od ponavljanja i starijih kadrova.
        self._seen_frames_per_track[track_id] = {(s.source_epoch, s.frame_id) for s in win}

    def update(
        self,
        observations: tuple[PlateObservation, ...] | list[PlateObservation],
        *,
        source_epoch: str,
        now_monotonic_ns: int,
        profile: str,
        direction: str,
        roi_key: str = "FULL",
    ) -> ConsensusResult:
        """Obrađuje sva opažanja jednog kadra i vraća aktualni status / stabilno očitanje."""
        ctx_sig = (source_epoch, profile, direction, roi_key)
        closed_from_ctx: tuple[int, ...] = ()
        if self._context_signature is not None and ctx_sig != self._context_signature:
            # Promjena izvora/epohe/profila/smjera/ROI-a poništava stare glasove
            keep_tracks = ctx_sig[0] == self._context_signature[0]
            closed_from_ctx = self.reset(reason="CONTEXT_CHANGED", keep_tracks=keep_tracks)
        self._context_signature = ctx_sig

        tr_res: TrackingFrameResult = self._tracker.update(
            observations,
            source_epoch=source_epoch,
            now_monotonic_ns=now_monotonic_ns,
        )
        all_closed = tuple(sorted(set(closed_from_ctx) | set(tr_res.closed_track_ids)))
        for cid in all_closed:
            self._windows.pop(cid, None)
            self._seen_frames_per_track.pop(cid, None)
            self._last_sample_ns_per_track.pop(cid, None)
            self._last_frame_id_per_track.pop(cid, None)

        # Prune prozore svih preostalih aktivnih putanja
        for tr in tr_res.active_tracks:
            self._prune_track_window(tr.track_id, now_monotonic_ns)

        # Ako je detektirana dvosmislenost (dvije tablice u zoni ili nejasno pridruživanje)
        if tr_res.ambiguous:
            return ConsensusResult(
                status=AccessStatus.AMBIGUOUS,
                stable_reading=None,
                leading_key=None,
                leading_votes=0,
                window_size=0,
                agreement_ratio=0.0,
                active_track_count=len(tr_res.active_tracks),
                closed_track_ids=all_closed,
                reason_code=tr_res.ambiguous_reason or "AMBIGUOUS",
                latest_observation=observations[0] if observations else None,
            )

        if not observations:
            # Putanja ostaje radi geometrijskog kontinuiteta, ali trenutačni
            # prazan kadar nije dokaz da stara tablica još ima pravo prolaza.
            return ConsensusResult(
                status=AccessStatus.NO_PLATE, stable_reading=None, leading_key=None,
                leading_votes=0, window_size=0, agreement_ratio=0.0,
                active_track_count=len(tr_res.active_tracks), closed_track_ids=all_closed,
                reason_code="NO_DETECTION", latest_observation=None,
            )

        if not tr_res.assignments and not tr_res.active_tracks:
            return ConsensusResult(
                status=AccessStatus.NO_PLATE,
                stable_reading=None,
                leading_key=None,
                leading_votes=0,
                window_size=0,
                agreement_ratio=0.0,
                active_track_count=0,
                closed_track_ids=all_closed,
                reason_code="NO_DETECTION",
                latest_observation=None,
            )

        # Dodaj nove uzorke za pridružene putanje (max 1 glas po (source_epoch, frame_id) i >= min_interval)
        for tid, obs in tr_res.assignments:
            win = self._windows.setdefault(tid, deque())
            seen = self._seen_frames_per_track.setdefault(tid, set())
            frame_key = (obs.source_epoch, obs.frame_id)
            if frame_key in seen:
                continue
            if obs.frame_id <= self._last_frame_id_per_track.get(tid, -1):
                continue
            last_ns = self._last_sample_ns_per_track.get(tid)
            if last_ns is not None and (obs.captured_monotonic_ns - last_ns) < self._min_interval_ns:
                continue

            acceptable, reject_reason = self._is_observation_acceptable(obs, expected_profile=profile)
            sample = ConsensusSample(
                source_epoch=obs.source_epoch,
                frame_id=obs.frame_id,
                captured_monotonic_ns=obs.captured_monotonic_ns,
                captured_utc_ms=obs.captured_utc_ms,
                acceptable=acceptable,
                normalized_key=obs.normalized_key if acceptable else None,
                profile=obs.profile,
                observation=obs,
                reject_reason=reject_reason,
            )
            win.append(sample)
            seen.add(frame_key)
            self._last_sample_ns_per_track[tid] = obs.captured_monotonic_ns
            self._last_frame_id_per_track[tid] = obs.frame_id
            self._prune_track_window(tid, now_monotonic_ns)

        # U jednoj traci bez dvosmislenosti postoji točno 1 aktivna putanja
        if len(tr_res.active_tracks) != 1:
            return ConsensusResult(
                status=AccessStatus.AMBIGUOUS if len(tr_res.active_tracks) > 1 else AccessStatus.NO_PLATE,
                stable_reading=None,
                leading_key=None,
                leading_votes=0,
                window_size=0,
                agreement_ratio=0.0,
                active_track_count=len(tr_res.active_tracks),
                closed_track_ids=all_closed,
                reason_code="MULTIPLE_ACTIVE_TRACKS" if len(tr_res.active_tracks) > 1 else "NO_ACTIVE_TRACK",
                latest_observation=observations[0] if observations else None,
            )

        active_tid = tr_res.active_tracks[0].track_id
        win = self._windows.get(active_tid, deque())
        latest_obs = (
            tr_res.assignments[0][1]
            if tr_res.assignments
            else (win[-1].observation if win else None)
        )
        if not win:
            return ConsensusResult(
                status=AccessStatus.NO_PLATE if latest_obs is None else AccessStatus.UNREADABLE,
                stable_reading=None,
                leading_key=None,
                leading_votes=0,
                window_size=0,
                agreement_ratio=0.0,
                active_track_count=1,
                closed_track_ids=all_closed,
                reason_code="EMPTY_WINDOW",
                latest_observation=latest_obs,
            )

        total_samples = len(win)
        acceptable_samples = [s for s in win if s.acceptable and s.normalized_key is not None]
        if not acceptable_samples:
            return ConsensusResult(
                status=AccessStatus.UNREADABLE,
                stable_reading=None,
                leading_key=None,
                leading_votes=0,
                window_size=total_samples,
                agreement_ratio=0.0,
                active_track_count=1,
                closed_track_ids=all_closed,
                reason_code=win[-1].reject_reason or "UNREADABLE_SAMPLES",
                latest_observation=latest_obs,
            )

        counts = Counter(s.normalized_key for s in acceptable_samples if s.normalized_key is not None)
        winner_key, winner_votes = counts.most_common(1)[0]
        agreement = winner_votes / total_samples

        winner_samples = [s for s in acceptable_samples if s.normalized_key == winner_key]
        distinct_frames = len({(s.source_epoch, s.frame_id) for s in winner_samples})
        span_ns = winner_samples[-1].captured_monotonic_ns - winner_samples[0].captured_monotonic_ns
        last_winner = winner_samples[-1]
        winner_age_ns = now_monotonic_ns - last_winner.captured_monotonic_ns

        # Provjeri SVE uvjete stabilnosti (SDD §11.3)
        if winner_votes < self._cfg.minimum_votes or distinct_frames < self._cfg.minimum_votes:
            reason = "INSUFFICIENT_VOTES"
        elif agreement < self._cfg.minimum_agreement:
            reason = "INSUFFICIENT_AGREEMENT"
        elif span_ns < self._min_span_ns:
            reason = "INSUFFICIENT_TIME_SPAN"
        elif winner_age_ns > self._max_age_ns:
            reason = "STALE_WINNER_OBSERVATION"
        else:
            reading = StableReading(
                source_id=last_winner.observation.source_id,
                source_epoch=last_winner.source_epoch,
                track_id=active_tid,
                normalized_key=winner_key,
                profile=profile,
                votes=winner_votes,
                window_size=total_samples,
                agreement_ratio=agreement,
                span_ms=span_ns / 1_000_000.0,
                last_observation=last_winner.observation,
                last_captured_monotonic_ns=last_winner.captured_monotonic_ns,
                last_captured_utc_ms=last_winner.captured_utc_ms,
            )
            return ConsensusResult(
                status=AccessStatus.STABILIZING,  # Finalni status (ALLOWED/UNKNOWN/...) određuje AccessService!
                stable_reading=reading,
                leading_key=winner_key,
                leading_votes=winner_votes,
                window_size=total_samples,
                agreement_ratio=agreement,
                active_track_count=1,
                closed_track_ids=all_closed,
                reason_code="CONSENSUS_REACHED",
                latest_observation=latest_obs,
            )

        return ConsensusResult(
            status=AccessStatus.STABILIZING,
            stable_reading=None,
            leading_key=winner_key,
            leading_votes=winner_votes,
            window_size=total_samples,
            agreement_ratio=agreement,
            active_track_count=1,
            closed_track_ids=all_closed,
            reason_code=reason,
            latest_observation=latest_obs,
        )
