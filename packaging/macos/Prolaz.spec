# -*- mode: python ; coding: utf-8 -*-
"""Finalna PyInstaller .spec konfiguracija za samostalni macOS Prolaz.app (PACK-003, PACK-004).

- Windowed/onedir .app (bez terminala u redovitom radu).
- Bundle ID: hr.seminar.prolaz, DisplayName: Prolaz.
- Sadrži isključivo NSCameraUsageDescription (bez zahtjeva za mikrofon ili LAN jer je PRESENTER-001 excluded).
- Ne sadrži korisničke apsolutne putanje, bazu, .venv ni neredistributivne težine/skupove.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules, copy_metadata

PROJECT_ROOT = Path(SPECPATH).resolve().parents[1]

datas = [
    (str(PROJECT_ROOT / "config" / "defaults.toml"), "config"),
    (str(PROJECT_ROOT / "config" / "demo_plates.json"), "config"),
    (str(PROJECT_ROOT / "model_assets" / "models.lock.json"), "model_assets"),
    (str(PROJECT_ROOT / "THIRD_PARTY_NOTICES.md"), "."),
    (str(PROJECT_ROOT / "src" / "prolaz" / "persistence" / "migrations" / "001_initial.sql"), "prolaz/persistence/migrations"),
    (str(PROJECT_ROOT / "assets" / "demo_plates"), "assets/demo_plates"),
    (str(PROJECT_ROOT / "docs" / "mobitel.txt"), "docs"),
]
for _pkg in (
    "prolaz",
    "PySide6",
    "fast-alpr",
    "fast-plate-ocr",
    "open-image-models",
    "onnxruntime",
    "opencv-python-headless",
    "Pillow",
    "matplotlib",
):
    datas += copy_metadata(_pkg)

binaries = []
binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "prolaz",
    "prolaz.app",
    "prolaz.cli",
    "prolaz.ui.main_window",
    "prolaz.vision.fastalpr_adapter",
    "onnxruntime",
    "fast_alpr",
    "fast_plate_ocr",
    "open_image_models",
    "cv2",
    "yaml",
    # savefig selects this backend dynamically for the SVG evaluation exports.
    "matplotlib.backends.backend_svg",
]
hiddenimports += collect_submodules("prolaz")

a = Analysis(
    [str(PROJECT_ROOT / "src" / "prolaz" / "__main__.py")],
    pathex=[str(PROJECT_ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "pytest",
        "pytestqt",
        "ruff",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineCore",
        "PySide6.Qt3DCore",
        "PySide6.QtQuick",
        "PySide6.QtQml",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Prolaz",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch="arm64",
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Prolaz",
)

app = BUNDLE(
    coll,
    name="Prolaz.app",
    icon=str(PROJECT_ROOT / "packaging" / "macos" / "icon.icns"),
    bundle_identifier="hr.seminar.prolaz",
    info_plist={
        "CFBundleName": "Prolaz",
        "CFBundleDisplayName": "Prolaz",
        "CFBundleIdentifier": "hr.seminar.prolaz",
        "CFBundleVersion": "0.1.1",
        "CFBundleShortVersionString": "0.1.1",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription": (
            "Prolaz · ALPR laboratorij koristi ugrađenu kameru za lokalno "
            "prepoznavanje registarskih tablica i softversku simulaciju rampe. "
            "Video se obrađuje isključivo lokalno na ovom računalu."
        ),
    },
)
