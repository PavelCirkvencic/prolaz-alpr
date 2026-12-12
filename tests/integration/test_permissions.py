"""Integracijski testovi upravljanja dopuštenjima, revizija, audita, granica T-07 i demo-setup (PERM-001..008)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from prolaz.domain.access import PermissionValidity, evaluate_permission_validity
from prolaz.domain.clock import FakeClock
from prolaz.domain.models import AccessStatus, Direction
from prolaz.domain.permissions import (
    DuplicatePermissionError,
    PermissionError,
    PermissionService,
    PolicyChangeEvent,
)
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import PermissionRepository


def test_permission_crud_revisions_audit_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "perm.sqlite3"
    clock = FakeClock(utc_ms=10_000)
    events: list[PolicyChangeEvent] = []

    db = Database(db_path, clock=clock)
    db.apply_migrations()
    svc = PermissionService(db, clock=clock, on_policy_changed=events.append)
    repo = PermissionRepository(db)

    # 1. Create normalizira unos, postavlja revision=1, zapisuje CREATE audit i emitira događaj
    rec = svc.create("zg 1234-ab", profile="HR_DEMO", owner_label="Test 1")
    assert rec.plate_key == "ZG1234AB"
    assert rec.namespace == "HR_DEMO"
    assert rec.revision == 1
    assert rec.enabled is True
    assert len(events) == 1 and events[0].action == "CREATE_PERMISSION"

    # 2. Neispravan unos i duplikat ne mijenjaju bazu i ne emitiraju lažni događaj
    with pytest.raises(PermissionError):
        svc.create("ČK123AB", profile="HR_DEMO")
    with pytest.raises(DuplicatePermissionError):
        svc.create("ZG1234AB", profile="HR_DEMO")
    assert len(events) == 1

    # 3. Lookup zahtijeva točan namespace
    assert repo.get_permission("HR_DEMO", "ZG1234AB") is not None
    assert repo.get_permission("LATIN_GENERAL", "ZG1234AB") is None

    # 4. Update povećava reviziju i bilježi before/after u audit_log
    clock.advance_ms(500)
    rec2 = svc.update(rec.id, owner_label="Test 1 ažurirano", notes="Napomena")
    assert rec2.revision == 2
    assert rec2.owner_label == "Test 1 ažurirano"
    assert len(events) == 2 and events[1].revision == 2

    # 5. Neuspjeli update (valid_until <= valid_from) ne smije povećati reviziju niti emitirati događaj
    with pytest.raises(PermissionError):
        svc.update(rec.id, valid_from_ms=5000, valid_until_ms=5000)
    assert svc.get_by_id(rec.id).revision == 2  # type: ignore[union-attr]
    assert len(events) == 2

    # 6. Deaktivacija i ponovna aktivacija ne brišu povijest i povećavaju reviziju
    clock.advance_ms(500)
    deact = svc.deactivate(rec.id, reason="Istek ugovora")
    assert deact.enabled is False and deact.revision == 3
    react = svc.reactivate(rec.id, reason="Produljeno")
    assert react.enabled is True and react.revision == 4

    audits = repo.list_audit_log(entity_type="plate_permission", entity_id=str(rec.id))
    assert [a["action"] for a in audits] == [
        "REACTIVATE_PERMISSION",
        "DEACTIVATE_PERMISSION",
        "UPDATE_PERMISSION",
        "CREATE_PERMISSION",
    ]
    assert audits[1]["before"]["enabled"] is True
    assert audits[1]["after"]["enabled"] is False

    # 7. Filtrirani pregled s parametriziranim SQL-om (SQL injection tekst ostaje običan string)
    svc.create("ST 4821-KM", profile="HR_DEMO", enabled=False)
    only_enabled = svc.list(namespace="HR_DEMO", enabled=True, limit=10, offset=0)
    assert [p.plate_key for p in only_enabled] == ["ZG1234AB"]
    inj = svc.list(namespace="HR_DEMO", search="' OR 1=1 --", limit=10)
    assert inj == []

    # 8. Ponovno otvaranje baze zadržava podatke i reviziju
    db.close()
    db2 = Database(db_path, clock=clock)
    svc2 = PermissionService(db2, clock=clock)
    reloaded = svc2.get("HR_DEMO", "ZG1234AB")
    assert reloaded is not None and reloaded.revision == 4 and reloaded.enabled is True
    db2.close()


def test_t07_validity_interval_boundaries_and_directions(tmp_path: Path) -> None:
    db = Database(tmp_path / "bounds.sqlite3", clock=FakeClock(utc_ms=1000))
    db.apply_migrations()
    svc = PermissionService(db, clock=FakeClock(utc_ms=1000))

    # Nepostojeće -> UNKNOWN
    assert evaluate_permission_validity(None, Direction.ENTRY, 1500).validity == PermissionValidity.UNKNOWN

    # Interval [2000, 5000), samo ENTRY
    rec = svc.create(
        "RI 731-MN",
        profile="HR_DEMO",
        valid_from_ms=2000,
        valid_until_ms=5000,
        entry_allowed=True,
        exit_allowed=False,
    )
    assert evaluate_permission_validity(rec, Direction.ENTRY, 1999).validity == PermissionValidity.EXPIRED
    assert evaluate_permission_validity(rec, Direction.ENTRY, 2000).validity == PermissionValidity.ACTIVE
    assert evaluate_permission_validity(rec, Direction.ENTRY, 4999).validity == PermissionValidity.ACTIVE
    assert evaluate_permission_validity(rec, Direction.ENTRY, 5000).validity == PermissionValidity.EXPIRED

    # Smjer EXIT nije dopušten iako je u intervalu
    exit_chk = evaluate_permission_validity(rec, Direction.EXIT, 3000)
    assert exit_chk.validity == PermissionValidity.WRONG_DIRECTION
    assert exit_chk.access_status == AccessStatus.BLOCKED

    # Deaktivirano -> BLOCKED (različito od UNKNOWN i EXPIRED)
    deact = svc.deactivate(rec.id)
    assert evaluate_permission_validity(deact, Direction.ENTRY, 3000).validity == PermissionValidity.BLOCKED
    assert evaluate_permission_validity(deact, Direction.ENTRY, 3000).access_status == AccessStatus.BLOCKED
    db.close()


def test_demo_setup_cli_idempotent_and_isolated(tmp_path: Path) -> None:
    # Stvori odvojenu korisničku bazu i provjeri da je demo-setup NE dira!
    user_db = tmp_path / "prolaz.sqlite3"
    user_db.write_text("user-sentinel", encoding="utf-8")

    r1 = subprocess.run(
        [sys.executable, "-m", "prolaz", "demo-setup", "--data-dir", str(tmp_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode == 0, r1.stderr
    p1 = json.loads(r1.stdout)
    assert len(p1["created"]) == 8
    assert p1["already_present"] == []
    assert user_db.read_text(encoding="utf-8") == "user-sentinel"

    # Drugi poziv je idempotentan: 8 poznatih iz galerije; 2 ostaju UNKNOWN.
    r2 = subprocess.run(
        [sys.executable, "-m", "prolaz", "demo-setup", "--data-dir", str(tmp_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, r2.stderr
    p2 = json.loads(r2.stdout)
    assert p2["created"] == []
    assert len(p2["already_present"]) == 8
