# Obavijesti o bibliotekama, modelima i resursima trećih strana (THIRD_PARTY_NOTICES)

**Projekt:** Prolaz · ALPR laboratorij  
**Načelo (SDD §24.4, MODEL-003):** Licenca Python omotača (npr. MIT) **ne prenosi se automatski** na preuzete težine neuronskih mreža, fontove ni skupove slika. Ondje gdje autor težina nije objavio nedvosmislenu licencu za samu datoteku težina, polje `weights_license` označeno je kao `unknown`, a javna redistribucija tih težina u repozitoriju je onemogućena (`redistributable_in_repo = false`).

---

## 1. Python runtime i razvojne biblioteke

| Paket | Instalirana verzija | Licenca (iz paketa/upstreama) | Uloga u projektu |
|---|---:|---|---|
| PySide6 / Qt for Python | 6.11.3 | LGPL-3.0-only / GPL / Commercial (Qt) | Lokalno desktop grafičko sučelje |
| fast-alpr | 0.4.0 | MIT (omotač) | Referentno ALPR sučelje i definicije |
| fast-plate-ocr | 1.1.0 | MIT (omotač) | Lokalni ONNX OCR izvršitelj |
| open-image-models | 0.6.0 | MIT (omotač) | Lokalni YOLOv9 ONNX detektor |
| onnxruntime | 1.32.0 | MIT | Lokalna CPU ONNX inferencija |
| opencv-python-headless | 5.1.0.95 | Apache-2.0 | Učitavanje kamere, slika i obrada kadrova |
| NumPy | 2.4.6 | BSD-3-Clause | Numerička polja i obrada slika |
| Pillow | 13.0.0 | MIT-CMU | Generiranje PNG predložaka i kontaktnih listova |
| matplotlib | 3.11.2 | PSF-based (matplotlib) | Generiranje evaluacijskih grafikona |
| PyYAML | 6.0.4 | MIT | Čitanje konfiguracije OCR modela |
| pytest / pytest-qt / ruff / PyInstaller | 9.2.0 / 4.5.0 / 0.17.6 / 6.22.3 | MIT / GPL-2.0-or-later s bootloader iznimkom (PyInstaller) | Testiranje, lint i macOS pakiranje |

---

## 2. Preuzete težine modela i konfiguracije (odvojeno od koda omotača)

Točni URL-ovi, veličine i lokalno izračunati SHA-256 kontrolni zbrojevi vode se u [`model_assets/models.lock.json`](model_assets/models.lock.json).

| Model | Izvorni release | Licenca omotača | Licenca težina | Redistribucija u Git repozitoriju |
|---|---|---|---|---|
| `yolo-v9-t-384-license-plate-end2end` | `ankandrew/open-image-models` (`releases/download/assets`) | MIT | **`unknown`** (nije eksplicitno deklarirana posebna licenca datoteke težina) | **NE** — preuzimati lokalno naredbom `python -m prolaz prepare-models` |
| `yolo-v9-t-512-license-plate-end2end` | `ankandrew/open-image-models` (`releases/download/assets`) | MIT | **`unknown`** | **NE** — preuzimati lokalno naredbom `python -m prolaz prepare-models` |
| `cct-s-v2-global-model` (ONNX + YAML) | `ankandrew/cnn-ocr-lp` (`releases/download/arg-plates`) | MIT | **`unknown`** (nije eksplicitno deklarirana zasebna licenca težina/skupa treniranja) | **NE** — preuzimati lokalno naredbom `python -m prolaz prepare-models` |
| `cct-xs-v2-global-model` (ONNX + YAML) | `ankandrew/cnn-ocr-lp` (`releases/download/arg-plates`) | MIT | **`unknown`** | **NE** — preuzimati lokalno naredbom `python -m prolaz prepare-models` |

> **Napomena za lokalno macOS `.app` pakiranje:** Težine se za osobnu lokalnu akademsku obranu čuvaju u korisničkom podatkovnom direktoriju (`model_cache_dir`) ili lokalnom osobnom paketu bez javne objave. Ne objavljivati težine s `weights_license = "unknown"` na javnom repozitoriju.

---

## 3. Skupovi podataka i demo predlošci

- **RodoSol-ALPR / UFPR-ALPR:** Strogo akademski, nekomercijalni skupovi bez prava redistribucije slika u repozitoriju (detalji u `datasets/README.md`).
- **Lokalni demo PNG predlošci tablica (`assets/demo_plates/`):** Izrađeni vlastitom Python skriptom projekta s izmišljenim kombinacijama oznaka (bez osobnih podataka stvarnih vozila).
