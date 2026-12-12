"""Lagano prostorno praćenje putanja u jednoj traci (TRACK-002..004, SDD §11.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from prolaz.domain.models import PlateObservation
from prolaz.vision.geometry import BBoxXYXY, bbox_center, compute_iou


@dataclass(frozen=True)
class TrackSnapshot:
    """Nepromjenjivo stanje jedne aktivne putanje s jedinstvenim (source_epoch, track_id)."""

    track_id: int
    source_epoch: str
    bbox_xyxy: BBoxXYXY
    first_seen_monotonic_ns: int
    last_seen_monotonic_ns: int
    frame_count: int


@dataclass(frozen=True)
class TrackingFrameResult:
    """Rezultat pridruživanja svih opažanja jednog kadra aktivnim putanjama."""

    assignments: tuple[tuple[int, PlateObservation], ...]
    active_tracks: tuple[TrackSnapshot, ...]
    closed_track_ids: tuple[int, ...]
    ambiguous: bool
    ambiguous_reason: str | None = None


@dataclass
class _MutableTrack:
    track_id: int
    source_epoch: str
    bbox_xyxy: BBoxXYXY
    first_seen_monotonic_ns: int
    last_seen_monotonic_ns: int
    frame_count: int = 1

    def snapshot(self) -> TrackSnapshot:
        return TrackSnapshot(
            track_id=self.track_id,
            source_epoch=self.source_epoch,
            bbox_xyxy=self.bbox_xyxy,
            first_seen_monotonic_ns=self.first_seen_monotonic_ns,
            last_seen_monotonic_ns=self.last_seen_monotonic_ns,
            frame_count=self.frame_count,
        )


def _bbox_diagonal(box: BBoxXYXY) -> float:
    return math.hypot(max(1, box[2] - box[0]), max(1, box[3] - box[1]))


def _center_distance(a: BBoxXYXY, b: BBoxXYXY) -> float:
    ax, ay = bbox_center(a)
    bx, by = bbox_center(b)
    return math.hypot(ax - bx, ay - by)


class PlateTracker:
    """Jednotračni tracker pravokutnika s monotonim istekom putanje i detekcijom dvosmislenosti.

    - Nikada ne spaja dvije fizičke tablice samo na temelju OCR teksta.
    - `track_id` je strogo rastući i nikada se ne reciklira ni nakon reseta ili nove epohe.
    - Putanja se zatvara tek nakon `track_lost_ms` monotonog vremena bez novog opažanja.
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.30,
        max_center_shift_ratio: float = 0.65,
        track_lost_ms: int = 1000,
        ambiguity_margin: float = 0.08,
    ) -> None:
        self._iou_threshold = float(iou_threshold)
        self._max_center_shift_ratio = float(max_center_shift_ratio)
        self._track_lost_ns = int(track_lost_ms) * 1_000_000
        self._ambiguity_margin = float(ambiguity_margin)

        self._next_track_id: int = 1
        self._current_epoch: str | None = None
        self._tracks: dict[int, _MutableTrack] = {}

    def reset(self, *, new_epoch: str | None = None) -> tuple[int, ...]:
        """Zatvara sve aktivne putanje bez recikliranja prethodnih track_id vrijednosti."""
        closed = tuple(sorted(self._tracks.keys()))
        self._tracks.clear()
        self._current_epoch = new_epoch
        return closed

    def active_tracks(self) -> tuple[TrackSnapshot, ...]:
        return tuple(t.snapshot() for t in self._tracks.values())

    def prune_lost(self, now_monotonic_ns: int) -> tuple[int, ...]:
        """Uklanja putanje koje nisu viđene barem `track_lost_ms` monotonog vremena."""
        expired = [
            tid
            for tid, tr in self._tracks.items()
            if (now_monotonic_ns - tr.last_seen_monotonic_ns) >= self._track_lost_ns
        ]
        for tid in expired:
            del self._tracks[tid]
        return tuple(sorted(expired))

    def _match_score(self, obs_box: BBoxXYXY, tr_box: BBoxXYXY) -> float | None:
        iou = compute_iou(obs_box, tr_box)
        if iou >= self._iou_threshold:
            return iou
        # Sekundarni geometrijski kriterij za blagi pomak: normalizirani pomak središta
        diag = max(_bbox_diagonal(obs_box), _bbox_diagonal(tr_box))
        dist = _center_distance(obs_box, tr_box)
        ratio = dist / diag
        if ratio <= self._max_center_shift_ratio:
            # Manji rezultat od direktnog IoU podudaranja, ali pozitivan za usporedbu
            return max(0.01, (1.0 - ratio) * self._iou_threshold * 0.9)
        return None

    def update(
        self,
        observations: tuple[PlateObservation, ...] | list[PlateObservation],
        *,
        source_epoch: str,
        now_monotonic_ns: int,
    ) -> TrackingFrameResult:
        """Ažurira aktivne putanje na temelju opažanja iz jednog kadra."""
        closed: list[int] = []
        if self._current_epoch is not None and source_epoch != self._current_epoch:
            closed.extend(self.reset(new_epoch=source_epoch))
        else:
            self._current_epoch = source_epoch
            closed.extend(self.prune_lost(now_monotonic_ns))

        if not observations:
            return TrackingFrameResult(
                assignments=(),
                active_tracks=self.active_tracks(),
                closed_track_ids=tuple(sorted(set(closed))),
                ambiguous=len(self._tracks) > 1,
                ambiguous_reason="MULTIPLE_ACTIVE_TRACKS" if len(self._tracks) > 1 else None,
            )

        # Izračunaj sve valjane geometrijske kandidate (obs_idx -> [(track_id, score)])
        cand_scores: dict[int, list[tuple[int, float]]] = {}
        for idx, obs in enumerate(observations):
            matches: list[tuple[int, float]] = []
            for tid, tr in self._tracks.items():
                sc = self._match_score(obs.bbox_xyxy, tr.bbox_xyxy)
                if sc is not None:
                    matches.append((tid, sc))
            matches.sort(key=lambda item: (-item[1], item[0]))
            cand_scores[idx] = matches

        # Provjeri dvosmisleno pridruživanje (jedno opažanje jednako blizu dvjema putanjama
        # ili dva opažanja jednako blizu istoj putanji)
        for matches in cand_scores.values():
            if len(matches) >= 2 and abs(matches[0][1] - matches[1][1]) <= self._ambiguity_margin:
                return TrackingFrameResult(
                    assignments=(),
                    active_tracks=self.active_tracks(),
                    closed_track_ids=tuple(sorted(set(closed))),
                    ambiguous=True,
                    ambiguous_reason="AMBIGUOUS_TRACK_ASSOCIATION",
                )

        # Pohlepno jednoznačno 1-na-1 pridruživanje po najvećem geometrijskom rezultatu
        all_pairs: list[tuple[float, int, int]] = []
        for idx, matches in cand_scores.items():
            for tid, sc in matches:
                all_pairs.append((sc, idx, tid))
        all_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))

        used_obs: set[int] = set()
        used_tracks: set[int] = set()
        assigned_map: dict[int, int] = {}

        for sc, idx, tid in all_pairs:
            if idx in used_obs or tid in used_tracks:
                continue
            # Provjeri natječe li se drugo opažanje za istu putanju s gotovo istim rezultatom
            competing = [
                other_sc
                for other_sc, other_idx, other_tid in all_pairs
                if other_tid == tid and other_idx != idx and other_idx not in used_obs
            ]
            if competing and abs(sc - max(competing)) <= self._ambiguity_margin:
                return TrackingFrameResult(
                    assignments=(),
                    active_tracks=self.active_tracks(),
                    closed_track_ids=tuple(sorted(set(closed))),
                    ambiguous=True,
                    ambiguous_reason="AMBIGUOUS_OBSERVATION_COMPETITION",
                )
            used_obs.add(idx)
            used_tracks.add(tid)
            assigned_map[idx] = tid

        assignments: list[tuple[int, PlateObservation]] = []
        for idx, obs in enumerate(observations):
            if idx in assigned_map:
                tid = assigned_map[idx]
                tr = self._tracks[tid]
                tr.bbox_xyxy = obs.bbox_xyxy
                tr.last_seen_monotonic_ns = obs.captured_monotonic_ns
                tr.frame_count += 1
                assignments.append((tid, obs))
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = _MutableTrack(
                    track_id=tid,
                    source_epoch=source_epoch,
                    bbox_xyxy=obs.bbox_xyxy,
                    first_seen_monotonic_ns=obs.captured_monotonic_ns,
                    last_seen_monotonic_ns=obs.captured_monotonic_ns,
                    frame_count=1,
                )
                assignments.append((tid, obs))

        # Dvije aktivne putanje u istoj traci su dvosmislene (ali svaka čuva vlastiti track_id)
        multi_track = len(self._tracks) > 1 or len(observations) > 1
        return TrackingFrameResult(
            assignments=tuple(assignments),
            active_tracks=self.active_tracks(),
            closed_track_ids=tuple(sorted(set(closed))),
            ambiguous=multi_track,
            ambiguous_reason="MULTIPLE_PLATES_IN_LANE" if multi_track else None,
        )
