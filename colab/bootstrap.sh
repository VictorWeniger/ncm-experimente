#!/usr/bin/env bash
# Einmal pro Session: NCM-Upstream holen, Pakete installieren, Checkpoints/Daten laden.
# Idempotent (laedt nur, was fehlt). Laeuft auf Colab und auf gemieteter GPU gleich.
# Aufruf aus dem Repo-Root:  bash colab/bootstrap.sh
set -uo pipefail
cd "$(dirname "$0")/.."                      # Repo-Root
NCM_COMMIT=c70274273f489abc73832b2b98584a8483b6b203

echo "== Pakete installieren"
pip install -q omegaconf hydra-core regex "transformers>=4.51" "huggingface_hub>=0.34" \
  datasets rouge_score sacrebleu sentencepiece sacremoses

echo "== NCM-Upstream (fester Commit $NCM_COMMIT)"
[ -d ncm/.git ] || git clone -q https://github.com/HazyResearch/ncm.git ncm
git -C ncm fetch -q origin "$NCM_COMMIT" 2>/dev/null || true
git -C ncm checkout -q "$NCM_COMMIT"

echo "== GPU"
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      "|", (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "KEINE GPU!"))
PY

echo "== Checkpoints (Sudoku hard+medium + alle Benchmark-Modelle inkl. OWT)"
hf download hazyresearch/ncm-checkpoints \
  --include "sudoku/*" --include "tinystories/*" --include "lm1b/*" \
  --include "xsum/*" --include "wmt14/*" --include "owt/*" \
  --local-dir artifacts

echo "== Datensaetze"
hf download hazyresearch/ncm-datasets --repo-type dataset \
  --include "sudoku/*" --include "xsum/*" --include "wmt14/*" \
  --local-dir data

echo "Bootstrap fertig."
