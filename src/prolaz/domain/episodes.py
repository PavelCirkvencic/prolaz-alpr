"""Upravljanje jedinstvenim epizodama odluka i uvjetima ponovnog naoružavanja (TRACK-010, TRACK-011)."""

from __future__ import annotations

from dataclasses import dataclass

from prolaz.domain.models import Direction


def make_episode_key(source_epoch: str, track_id: int, direction: Direction | str) -> str:
    """Gradi jedinstveni ključ fizičke epizode iz (source_epoch, track_id, direction).

    Revizija dopuštenja NAMJERNO NIJE dio ključa epizode (SDD §11.4): promjena prava sama
    po sebi ne smije stvoriti novu prolaznu epizodu dok tablica stoji pred kamerom.
    """
    dir_val = direction.value if isinstance(direction, Direction) else str(direction)
    return f"{source_epoch}:track-{int(track_id)}:{dir_val}"


@dataclass(frozen=True)
class RearmCheck:
    allowed_to_decide: bool
    episode_key: str
    reason_code: str


class EpisodeManager:
    """Sprječava duple odluke unutar iste epizode i provodi pravila ponovnog naoružavanja.

    Pravila (SDD §11.4):
    1. Ista fizička epizoda `(source_epoch, track_id, direction)` može proizvesti najviše jednu
       trajnu odluku — držanje tablice 15 s pred kamerom NIKADA ne otvara novu epizodu samo
       zato što je istekao 5-sekundni cooldown.
    2. Za novu prolaznu epizodu iste oznake i smjera moraju istodobno biti ispunjeni:
       - prethodna putanja je stvarno nestala (zatvorena nakon >= track_lost_ms = 1000 ms),
       - prethodni ciklus rampe je završen (`barrier_cycle_active == False`),
       - istekao je dodatni cooldown (`cooldown_ms` = 5000 ms) za `(namespace, plate_key, direction)`.
    """

    def __init__(self, *, cooldown_ms: int = 5000) -> None:
        self._cooldown_ns = int(cooldown_ms) * 1_000_000
        self._decided_episodes: set[str] = set()
        # (namespace, plate_key, direction) -> (decided_monotonic_ns, track_id, track_disappeared)
        self._last_plate_decision: dict[tuple[str, str, str], tuple[int, int, bool]] = {}

    def on_tracks_closed(self, closed_track_ids: tuple[int, ...] | list[int]) -> None:
        """Bilježi da je prethodno odlučena putanja stvarno nestala (>= track_lost_ms)."""
        if not closed_track_ids:
            return
        closed_set = set(closed_track_ids)
        for key, (ts_ns, tid, disappeared) in list(self._last_plate_decision.items()):
            if tid in closed_set and not disappeared:
                self._last_plate_decision[key] = (ts_ns, tid, True)

    def reset_for_new_source(self) -> None:
        """Pri promjeni izvora prethodne putanje više ne postoje u kadru."""
        for key, (ts_ns, tid, _) in list(self._last_plate_decision.items()):
            self._last_plate_decision[key] = (ts_ns, tid, True)

    def check_rearm(
        self,
        *,
        source_epoch: str,
        track_id: int,
        namespace: str,
        plate_key: str,
        direction: Direction,
        now_monotonic_ns: int,
        barrier_cycle_active: bool,
    ) -> RearmCheck:
        """Provjerava smije li ova stabilna putanja proizvesti novu odluku."""
        ep_key = make_episode_key(source_epoch, track_id, direction)

        # 1. Ista fizička epizoda već je odlučena (čak i ako je tablica držana 15+ s)
        if ep_key in self._decided_episodes:
            return RearmCheck(
                allowed_to_decide=False,
                episode_key=ep_key,
                reason_code="EPISODE_ALREADY_DECIDED",
            )

        # 2. Prethodni ciklus rampe još traje
        if barrier_cycle_active:
            return RearmCheck(
                allowed_to_decide=False,
                episode_key=ep_key,
                reason_code="BARRIER_CYCLE_ACTIVE",
            )

        plate_sig = (namespace, plate_key, direction.value)
        prev = self._last_plate_decision.get(plate_sig)
        if prev is not None:
            prev_ts_ns, prev_tid, disappeared = prev
            # 3. Ako prethodna putanja iste oznake nije stvarno nestala (>= track_lost_ms), zabrani!
            if not disappeared:
                return RearmCheck(
                    allowed_to_decide=False,
                    episode_key=ep_key,
                    reason_code="PLATE_NEVER_DISAPPEARED",
                )
            # 4. Dodatni cooldown za istu oznaku i smjer
            if (now_monotonic_ns - prev_ts_ns) < self._cooldown_ns:
                return RearmCheck(
                    allowed_to_decide=False,
                    episode_key=ep_key,
                    reason_code="COOLDOWN_ACTIVE",
                )

        return RearmCheck(
            allowed_to_decide=True,
            episode_key=ep_key,
            reason_code="REARMED",
        )

    def record_decision(
        self,
        *,
        episode_key: str,
        track_id: int,
        namespace: str,
        plate_key: str,
        direction: Direction,
        decided_monotonic_ns: int,
    ) -> None:
        """Trajno u memoriji sesije bilježi da je ova epizoda odlučena."""
        self._decided_episodes.add(episode_key)
        self._last_plate_decision[(namespace, plate_key, direction.value)] = (
            int(decided_monotonic_ns),
            int(track_id),
            False,
        )
