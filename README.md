# Prolaz — Offline Desktop ALPR & Simulated Access Control

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6%20(Qt6)-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20CPU-005CED)](https://onnxruntime.ai/)
[![Tests](https://img.shields.io/badge/pytest-171%20passed-22C55E)](#testing--code-quality)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)

**Prolaz** is a local, offline-first desktop application for **Automatic License Plate Recognition (ALPR)**, temporal multi-frame confirmation, allowlist access control, software-simulated barrier operation, vehicle visit tracking, and reproducible offline evaluation — built with **Python, PySide6 (Qt Widgets), OpenCV, local ONNX Runtime (CPU), and SQLite**.

> **Project Context:** Developed as a 3rd-year university seminar project in *Cognitive Informatics* (Faculty project, 2026) and engineered as a complete, standalone local desktop system for macOS (Apple Silicon `arm64`). The application UI is localized in Croatian; code structure, tests, CLI, and documentation are engineered for clarity and reproducibility.

![Prolaz Live View — Real-World Snow Scene Detected and Allowed](docs/screenshots/01_live_allowed.png)

*Live view running real local ONNX inference (`YOLOv9-t` + `CCT-S v2`) on a real falling-snow photograph ([Second Honda Accord in the snow](https://commons.wikimedia.org/wiki/File:Second_Honda_Accord_in_the_snow,_February_2009._(13151401605).jpg) by Charlie from United Kingdom, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), cropped to 16:9 with Prolaz UI overlay).*

---

## Models & Core Techniques

Prolaz intentionally separates **pretrained vision models** from **custom application and domain logic**:

1. **License Plate Detection — `YOLOv9-t` (`yolo-v9-t-384-license-plate-end2end`)**  
   Concrete deployment of the 2024 YOLOv9 architecture ([*YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information*, Wang et al., 2024](https://arxiv.org/abs/2402.13616)), using pretrained end-to-end ONNX plate-detection weights via [`open-image-models`](https://github.com/ankandrew/open-image-models).
2. **Optical Character Recognition — `CCT-S v2` (`cct-s-v2-global-model`)**  
   Compact Convolutional Transformer architecture ([*Escaping the Big Data Paradigm with Compact Transformers*, Hassani et al., 2021](https://arxiv.org/abs/2104.05704)), recommended as the default global plate OCR model in the [FastPlateOCR Model Zoo](https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/). Also supports switching to `cct-xs-v2-global-model` (`fast` profile) for speed/accuracy comparison.
3. **Multi-Frame Temporal Consensus & Abstention (Custom Application Logic)**  
   Implemented from scratch as deterministic domain logic (not a reproduction of a specific paper):
   - Single-frame noisy reads never open the barrier. Plates are tracked via IoU across frames and must reach **≥ 5 matching readings** within a bounded sliding window (max 8 samples / 2000 ms, ≥ 75% agreement, ≥ 400 ms time span, ≤ 500 ms freshness).
   - Low-confidence whole-plate or per-character readings explicitly **abstain** (`UNREADABLE` / `STABILIZING`) rather than guessing.
   - **No fuzzy allowlist matching** (e.g., `O` is never silently coerced to `0`, nor `I` to `1`): access decisions rely strictly on exact normalized keys within the active profile/namespace.

---

## Engineering Highlights

- **Non-blocking Real-Time Architecture:** Camera capture (30 FPS) and ONNX CPU inference (~12–13 FPS on Apple M2) run on separate worker threads coupled by a single-slot `LatestFrameBuffer`, eliminating queue buildup and UI stalls. Inference always receives the original unmirrored BGR frame while preview mirroring and letterbox/ROI coordinate transforms stay strictly in the display layer.
- **Transactional SQLite Persistence & Outbox Pattern:** Schema migrations, soft-deactivated permissions with revision tracking (preserving full audit history), idempotent passage episodes (preventing duplicate gate triggers while a plate stays in view), and a transactional outbox for barrier commands (stale `PENDING`/`SENT` commands are marked `INTERRUPTED` on restart instead of replaying).
- **Separate Passage Confirmation & Visit Duration:** Detecting a plate, granting access (`ALLOWED`), acknowledging barrier open (`OPEN_ACK`), and confirming simulated vehicle passage are modeled as distinct events. Visits open and close only upon explicit simulated passage confirmation.
- **Reproducible Offline Evaluation Harness:** Decoupled from allowlists and barrier logic; supports both full-frame `image_e2e` and ground-truth-crop `ocr_oracle` modes, computes IoU detection precision/recall, exact match, micro CER, coverage/abstention, and p50/p95 warm latency, and exports structured artifacts (`run.json`, `predictions.jsonl`, `metrics.json`, CSV, plots).
- **Polished Desktop UX & Native Onboarding:** Five structured views (*Live*, *Permissions*, *Events & Visits*, *Evaluation*, *Settings & Diagnostics*), interactive mouse-drawn ROI, UTF-8 CSV/JSON export, a custom **native PySide6 Spotlight Product Tour** (Gaussian-blurred backdrop with sharp element cutout and contextual first-visit guides), and standalone macOS `.app` bundling via PyInstaller.

---

## Architecture

![Prolaz System Architecture](docs/architecture.svg)

```text
src/prolaz/
├── domain/          # Normalization, plate profiles, temporal consensus, episodes, permissions, access & visits
├── vision/          # Camera/image/video sources, LatestFrameBuffer, ONNX FastALPR adapter, IoU tracker, quality checks
├── persistence/     # SQLite connection manager, versioned SQL migrations, repositories & transactional outbox
├── barrier/         # BarrierAdapter interface, software BarrierSimulator state machine & OutboxDispatcher
├── evaluation/      # JSONL manifest validator, offline image_e2e / ocr_oracle runner, metrics & matplotlib plots
├── ui/              # PySide6 MainWindow, 5 views, BarrierSimulatorWidget, native SpotlightTourOverlay & theme
├── controller.py    # Unidirectional UI/domain orchestrator
└── cli.py           # CLI entrypoints: gui, doctor, prepare-models, demo-setup, validate-manifest, evaluate, export
```

---

## UI Walkthrough

| Events & Visits Audit Log (`Prolasci`) | Offline Evaluation Inspector (`Evaluacija` — Real Rain Sample `T34`) |
| :---: | :---: |
| ![Events and Visits](docs/screenshots/02_events_and_visits.png) | ![Evaluation View](docs/screenshots/03_evaluation_results.png) |

*Evaluation inspector showing real heavy-rain sample `T34` (`32-CL-23`, green ground-truth box + red model prediction box; source photo [Driving in the rain, Funchal](https://commons.wikimedia.org/wiki/File:Driving_in_the_rain,_Funchal_-_Nov_2010_-_01.jpg) by Alexander Baxevanis, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)).*

<details>
<summary><strong>Native PySide6 Spotlight Onboarding Tour (click to expand)</strong></summary>

![Spotlight Tour Overlay](docs/screenshots/04_spotlight_tour.png)

</details>

---

## Empirical Evaluation (35 Real-World Photographs)

The standalone macOS build (`Prolaz 0.1.1`, Apple Silicon `arm64`, `CPUExecutionProvider`, `LATIN_GENERAL` profile, `detection_threshold=0.22`, `ocr_score_threshold=0.70`, `char_min_score_threshold=0.45`) was evaluated end-to-end (`image_e2e`, full uncropped frames) on **35 real-world photographs** (30 from [OpenALPR benchmarks](https://github.com/openalpr/benchmarks) + 5 from Wikimedia Commons) spanning 21 distinct conditions: bright daylight, shadow, backlight, distance, overcast, wet roads, monochrome, oblique perspective, sun reflection, low light, frost, sun glare, night, dusk, artificial garage lighting, partial occlusion, snow on plate, falling snow, rain/spray, and fog.

| Metric | Measured Result |
|---|---:|
| Target plate detection (`IoU ≥ 0.50`) | **35 / 35 (100.0 %)** |
| Target plate detection (`IoU ≥ 0.75`) | 32 / 35 (91.4 %) |
| Exact match & accepted (34 legible reference plates) | **31 / 34 (91.18 %)** |
| Wilson 95% CI for exact match (31 / 34) | 77.04 % – 96.95 % |
| Accuracy among accepted readings | **31 / 33 (93.94 %)** |
| Abstention on legible target plates | 1 / 34 (2.94 %) |
| Micro Character Error Rate (CER) on 34 plates | **5 / 234 (2.14 %)** |
| Uncertain-GT rain photograph (`T33`) | Tracked separately (detected, excluded from OCR denominator) |

**Observed failure modes (documented transparently):**
- **Garage lighting (`T28`):** `SH0R7X` read as `SHOR7X` (`0`/`O` visual confusion — strictly counted as an error; no global `O`/`0` merging is performed).
- **Direct sun glare (`T29`):** `DH5X9P` produced candidate `D45X9P`, which the per-character threshold properly **abstained** from accepting.
- **Fog + non-standard stacked prefix (`T36`):** `G13 5359L` read as `5359L` (stacked prefix omitted by the single-line OCR model).

> **Scope note:** This 35-image set is a compact, diverse real-world evaluation set rather than a large traffic-scale benchmark; it does not include dedicated negative (no-plate) images and it is unknown whether public benchmark images appeared in upstream model pretraining.

### Reproducing the 35-Photo Evaluation

Third-party vehicle images are **not redistributed** in this repository. Frozen manifests, source URLs, attribution, and SHA-256 checksums are included in [`datasets/internet_eval_2026-12-12/`](datasets/internet_eval_2026-12-12/):

```bash
# 1. Fetch the 35 images from their original public URLs with strict SHA-256 verification
python scripts/evaluation/fetch_internet_dataset.py

# 2. Validate manifest integrity
python -m prolaz validate-manifest \
  --manifest datasets/internet_eval_2026-12-12/manifest.jsonl \
  --dataset-root datasets/internet_eval_2026-12-12

# 3. Run full end-to-end evaluation
python -m prolaz evaluate \
  --manifest datasets/internet_eval_2026-12-12/manifest.jsonl \
  --dataset-root datasets/internet_eval_2026-12-12 \
  --output reports/reproduced_eval \
  --mode image_e2e
```

---

## Quick Start (macOS / Apple Silicon)

### 1. Environment Setup

```bash
git clone https://github.com/PavelCirkvencic/prolaz-alpr.git
cd prolaz-alpr

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

*(Pinned macOS `arm64` dependency versions tested on Apple M2 are recorded in [`requirements-macos-arm64.lock.txt`](requirements-macos-arm64.lock.txt).)*

### 2. Download & Verify Local ONNX Models (One-Time, Requires Internet)

ONNX model weights are **not committed** to this repository due to upstream weight-license clarity (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`model_assets/models.lock.json`](model_assets/models.lock.json)). Fetch and SHA-256-verify them into your local user data directory:

```bash
python -m prolaz prepare-models --profile balanced
# Optional: also download the lighter CCT-XS OCR model for speed comparison
python -m prolaz prepare-models --profile fast
```

### 3. Run the Application (Offline After Setup)

```bash
# Environment diagnostics (does not open the camera or download models)
python -m prolaz doctor

# Launch GUI with an isolated demo database preloaded with synthetic demo plates
python -m prolaz gui --demo

# Launch GUI with your regular SQLite database
python -m prolaz gui
```

### 4. Build Standalone macOS `.app` Bundle (Optional)

```bash
python scripts/build_macos.py
# Produces dist/Prolaz.app (camera permission requested once by macOS on first live launch)
```

---

## Testing & Code Quality

```bash
QT_QPA_PLATFORM=offscreen pytest -q
ruff check src scripts tests
```

Verified on macOS `arm64` (Python 3.11.7): **171 passed, 0 failed, 0 skipped** across unit and Qt integration tests (normalization, diacritics, temporal consensus, episode re-arming, SQLite migrations & outbox transactions, barrier simulator, visit durations, metrics, Spotlight tours, and full controller vertical flow); **`ruff check` clean (0 warnings)**.

---

## Limitations & Safety Notice

- **Software Simulation Only:** The barrier (`SIMULACIJA RAMPE`) is purely a software state machine for laboratory demonstration and never controls physical gates or hardware.
- **No Anti-Spoofing:** Displaying a license plate photo on a smartphone screen is intentionally supported for desktop camera demonstrations; this system is **not** a production security gate.
- **Script / Layout Boundaries:** `cct-s-v2-global-model` recognizes Latin `A–Z` and `0–9` up to 10 characters. Non-Latin scripts (Cyrillic, Arabic, Greek, CJK) and multi-row/stacked plates are outside the model's supported scope.

---

## Licensing & Attribution

- **Original Source Code:** Licensed under the [MIT License](LICENSE).
- **Third-Party Libraries & Model Weights:** Wrapper packages (`fast-alpr`, `fast-plate-ocr`, `open-image-models`) are MIT-licensed, PySide6/Qt is LGPL-3.0, and externally downloaded ONNX weights have separately tracked provenance in [`model_assets/models.lock.json`](model_assets/models.lock.json) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Documentation Screenshot Photos:** Real-world weather photographs visible inside the README screenshots are used under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) from Wikimedia Commons:
  - *Second Honda Accord in the snow, February 2009* (`LB57 AYW`) — Charlie from United Kingdom ([source](https://commons.wikimedia.org/wiki/File:Second_Honda_Accord_in_the_snow,_February_2009._(13151401605).jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)).
  - *Driving in the rain, Funchal - Nov 2010* (`32-CL-23`) — Alexander Baxevanis ([source](https://commons.wikimedia.org/wiki/File:Driving_in_the_rain,_Funchal_-_Nov_2010_-_01.jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)).
- **Development Transparency:** AI coding assistants were used during development alongside manual architectural design, code review, live webcam/dataset testing, debugging, and empirical evaluation.

---

## Author & Contact

**Pavel Cirkvenčić** — [pavelci2005@gmail.com](mailto:pavelci2005@gmail.com) · [GitHub (@PavelCirkvencic)](https://github.com/PavelCirkvencic)
