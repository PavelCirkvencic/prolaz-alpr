#!/bin/zsh
# Rezervni razvojni pokretač za Prolaz · ALPR laboratorij (PACK-013).
# Napomena: Ovo je rezervni razvojni način preko lokalnog .venv okruženja,
# a ne zamjena za samostalni dist/Prolaz.app paket.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_PY="${PROJECT_ROOT}/.venv/bin/python"

if [[ ! -x "${VENV_PY}" ]]; then
  echo "GREŠKA: Lokalni Python interpreter nije pronađen: ${VENV_PY}" >&2
  echo "Prvo pripremite okruženje prema README.md (ovaj launcher ne pokreće pip install ni sudo)." >&2
  exit 1
fi

cd "${PROJECT_ROOT}"
exec "${VENV_PY}" -m prolaz gui "$@"
