#!/usr/bin/env python3
"""Reproducibilni build CLI za samostalni macOS Prolaz.app (PACK-005, PACK-006)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = PROJECT_ROOT / "packaging" / "macos" / "Prolaz.spec"
DIST_APP = PROJECT_ROOT / "dist" / "Prolaz.app"
BUILD_WORK = PROJECT_ROOT / "build" / "Prolaz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gradi samostalni macOS dist/Prolaz.app putem PyInstallera.")
    parser.add_argument("--log-file", type=Path, default=PROJECT_ROOT / "reports" / "checks" / "build.log")
    parser.add_argument("--no-clean", action="store_true", help="Ne briši prethodni build/Prolaz i dist/Prolaz.app.")
    args = parser.parse_args(argv)

    pyinstaller = PROJECT_ROOT / ".venv" / "bin" / "pyinstaller"
    if not pyinstaller.exists():
        print(f"GREŠKA: PyInstaller nije pronađen u {pyinstaller}", file=sys.stderr)
        return 1
    if not SPEC_PATH.exists():
        print(f"GREŠKA: Spec datoteka ne postoji: {SPEC_PATH}", file=sys.stderr)
        return 1

    if not args.no_clean:
        if BUILD_WORK.exists():
            shutil.rmtree(BUILD_WORK)
        if DIST_APP.exists():
            shutil.rmtree(DIST_APP)
        dist_dir = PROJECT_ROOT / "dist" / "Prolaz"
        if dist_dir.exists():
            shutil.rmtree(dist_dir)

    env = os.environ.copy()
    # Spriječi blokiranje OpenCV AVFoundation TCC prompta tijekom PyInstaller analize
    env["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"

    cmd = [
        str(pyinstaller),
        "--noconfirm",
        "--clean",
        "--distpath",
        str(PROJECT_ROOT / "dist"),
        "--workpath",
        str(PROJECT_ROOT / "build"),
        str(SPEC_PATH),
    ]
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)
    args.log_file.write_text(
        f"$ {' '.join(cmd)}\n\n--- STDOUT ---\n{proc.stdout}\n\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )

    if proc.returncode != 0 or not DIST_APP.exists():
        print(f"GREŠKA builda (exit={proc.returncode}). Pogledajte {args.log_file}", file=sys.stderr)
        return proc.returncode or 1

    print(f"OK: Izgrađen samostalni paket: {DIST_APP}")
    print(f"Log spremljen u: {args.log_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
