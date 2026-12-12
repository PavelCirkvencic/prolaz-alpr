"""Domenski servis za upravljanje dopuštenjima, revizijama i audit zapisom (PERM-002..004)."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from prolaz.domain.clock import Clock, SystemClock
from prolaz.domain.normalization import normalize_plate
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import PermissionRepository, PlatePermissionRecord

PolicyChangedCallback = Callable[["PolicyChangeEvent"], None]


class PermissionError(ValueError):
    """Domenska greška pri validaciji ili promjeni prava pristupa."""


class DuplicatePermissionError(PermissionError):
    """Pokušaj stvaranja već postojećeg dopuštenja za isti (namespace, plate_key)."""


class PermissionNotFoundError(PermissionError):
    """Traženo dopuštenje ne postoji."""


@dataclass(frozen=True)
class PolicyChangeEvent:
    """Događaj emitiran ISKLJUČIVO nakon uspješnog commita izmjene prava."""

    action: str
    permission_id: int
    namespace: str
    plate_key: str
    revision: int
    enabled: bool
    occurred_at_ms: int


def _validate_bounds_and_directions(
    *,
    valid_from_ms: int | None,
    valid_until_ms: int | None,
    entry_allowed: bool,
    exit_allowed: bool,
) -> None:
    if valid_from_ms is not None and valid_until_ms is not None:
        if int(valid_until_ms) <= int(valid_from_ms):
            raise PermissionError(
                "Vrijeme isteka (valid_until) mora biti strogo nakon vremena početka (valid_from)."
            )
    if not entry_allowed and not exit_allowed:
        raise PermissionError(
            "Dopuštenje mora dopustiti barem jedan smjer (ulaz ili izlaz); za zabranu koristite deaktivaciju."
        )


class PermissionService:
    """Transakcijsko upravljanje pravima prolaza bez brisanja povijesti (SDD §14.4, §15.2)."""

    def __init__(
        self,
        db: Database,
        *,
        clock: Clock | None = None,
        on_policy_changed: PolicyChangedCallback | None = None,
    ) -> None:
        self._db = db
        self._repo = PermissionRepository(db)
        self._clock = clock or SystemClock()
        self._listeners: list[PolicyChangedCallback] = []
        if on_policy_changed is not None:
            self._listeners.append(on_policy_changed)

    def add_policy_listener(self, callback: PolicyChangedCallback) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def _emit_policy_changed(self, event: PolicyChangeEvent) -> None:
        for cb in list(self._listeners):
            cb(event)

    def get(self, namespace: str, plate_key: str) -> PlatePermissionRecord | None:
        return self._repo.get_permission(namespace, plate_key)

    def get_by_id(self, permission_id: int) -> PlatePermissionRecord | None:
        return self._repo.get_permission_by_id(permission_id)

    def list(
        self,
        *,
        namespace: str | None = None,
        search: str | None = None,
        enabled: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[PlatePermissionRecord]:
        return self._repo.list_permissions(
            namespace=namespace,
            search=search,
            enabled=enabled,
            limit=limit,
            offset=offset,
        )

    def create(
        self,
        raw_plate: str,
        *,
        profile: str = "HR_DEMO",
        display_text: str | None = None,
        owner_label: str = "",
        notes: str = "",
        enabled: bool = True,
        valid_from_ms: int | None = None,
        valid_until_ms: int | None = None,
        entry_allowed: bool = True,
        exit_allowed: bool = True,
        reason: str = "Dodavanje novog dopuštenja",
    ) -> PlatePermissionRecord:
        """Normalizira oznaku, validira granice i u jednoj transakciji stvara pravo (rev=1) i CREATE audit."""
        norm = normalize_plate(raw_plate, profile=profile)
        if not norm.valid or norm.normalized_key is None:
            raise PermissionError(
                f"Neispravna registarska oznaka '{raw_plate}' za profil {profile} (razlog: {norm.reason})."
            )
        _validate_bounds_and_directions(
            valid_from_ms=valid_from_ms,
            valid_until_ms=valid_until_ms,
            entry_allowed=entry_allowed,
            exit_allowed=exit_allowed,
        )
        disp = (display_text or raw_plate).strip() or norm.normalized_key
        now_ms = self._clock.utc_ms()

        try:
            with self._db.transaction() as conn:
                record = self._repo.insert_permission(
                    conn,
                    namespace=norm.namespace,
                    plate_key=norm.normalized_key,
                    display_text=disp,
                    owner_label=owner_label.strip(),
                    notes=notes.strip(),
                    enabled=enabled,
                    valid_from_ms=valid_from_ms,
                    valid_until_ms=valid_until_ms,
                    entry_allowed=entry_allowed,
                    exit_allowed=exit_allowed,
                    now_ms=now_ms,
                )
                self._repo.append_audit_log(
                    conn,
                    action="CREATE_PERMISSION",
                    entity_type="plate_permission",
                    entity_id=str(record.id),
                    before=None,
                    after=record.to_dict(),
                    reason=reason,
                    created_at_ms=now_ms,
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicatePermissionError(
                f"Oznaka '{norm.normalized_key}' već postoji u prostoru '{norm.namespace}'."
            ) from exc

        # Emitiraj tek nakon uspješnog commita!
        self._emit_policy_changed(
            PolicyChangeEvent(
                action="CREATE_PERMISSION",
                permission_id=record.id,
                namespace=record.namespace,
                plate_key=record.plate_key,
                revision=record.revision,
                enabled=record.enabled,
                occurred_at_ms=now_ms,
            )
        )
        return record

    def update(
        self,
        permission_id: int,
        *,
        display_text: str | None = None,
        owner_label: str | None = None,
        notes: str | None = None,
        enabled: bool | None = None,
        valid_from_ms: int | None | object = ...,
        valid_until_ms: int | None | object = ...,
        entry_allowed: bool | None = None,
        exit_allowed: bool | None = None,
        reason: str = "Uređivanje dopuštenja",
        audit_action: str = "UPDATE_PERMISSION",
    ) -> PlatePermissionRecord:
        """Ažurira pravo u transakciji, povećava revision, zapisuje before/after audit i emitira događaj nakon commita."""
        now_ms = self._clock.utc_ms()

        with self._db.transaction() as conn:
            existing = self._repo.get_permission_by_id(permission_id)
            if existing is None:
                raise PermissionNotFoundError(f"Dopuštenje #{permission_id} nije pronađeno.")

            new_disp = existing.display_text if display_text is None else display_text.strip()
            if not new_disp:
                raise PermissionError("Prikazni tekst oznake ne smije biti prazan.")
            new_owner = existing.owner_label if owner_label is None else owner_label.strip()
            new_notes = existing.notes if notes is None else notes.strip()
            new_enabled = existing.enabled if enabled is None else bool(enabled)
            new_from = existing.valid_from_ms if valid_from_ms is ... else valid_from_ms  # type: ignore[assignment]
            new_until = existing.valid_until_ms if valid_until_ms is ... else valid_until_ms  # type: ignore[assignment]
            new_entry = existing.entry_allowed if entry_allowed is None else bool(entry_allowed)
            new_exit = existing.exit_allowed if exit_allowed is None else bool(exit_allowed)

            _validate_bounds_and_directions(
                valid_from_ms=new_from,  # type: ignore[arg-type]
                valid_until_ms=new_until,  # type: ignore[arg-type]
                entry_allowed=new_entry,
                exit_allowed=new_exit,
            )

            updated = self._repo.update_permission(
                conn,
                permission_id=existing.id,
                display_text=new_disp,
                owner_label=new_owner,
                notes=new_notes,
                enabled=new_enabled,
                valid_from_ms=new_from,  # type: ignore[arg-type]
                valid_until_ms=new_until,  # type: ignore[arg-type]
                entry_allowed=new_entry,
                exit_allowed=new_exit,
                expected_revision=existing.revision,
                now_ms=now_ms,
            )
            self._repo.append_audit_log(
                conn,
                action=audit_action,
                entity_type="plate_permission",
                entity_id=str(updated.id),
                before=existing.to_dict(),
                after=updated.to_dict(),
                reason=reason,
                created_at_ms=now_ms,
            )

        self._emit_policy_changed(
            PolicyChangeEvent(
                action=audit_action,
                permission_id=updated.id,
                namespace=updated.namespace,
                plate_key=updated.plate_key,
                revision=updated.revision,
                enabled=updated.enabled,
                occurred_at_ms=now_ms,
            )
        )
        return updated

    def deactivate(
        self,
        permission_id: int,
        *,
        reason: str = "Deaktivacija prava pristupa",
    ) -> PlatePermissionRecord:
        """Deaktivira pravo bez brisanja povijesti događaja i boravaka (SDD §14.4)."""
        return self.update(
            permission_id,
            enabled=False,
            reason=reason,
            audit_action="DEACTIVATE_PERMISSION",
        )

    def reactivate(
        self,
        permission_id: int,
        *,
        reason: str = "Ponovna aktivacija prava pristupa",
    ) -> PlatePermissionRecord:
        """Ponovno aktivira prethodno deaktivirano pravo kroz istu transakcijsku putanju."""
        return self.update(
            permission_id,
            enabled=True,
            reason=reason,
            audit_action="REACTIVATE_PERMISSION",
        )
