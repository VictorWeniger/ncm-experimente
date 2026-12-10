#!/usr/bin/env bash
# Exp 4 – Kurzvergleich VOR teuren 5000er-Läufen. Ersetzt den Notebook-Hack (lr_probe.py):
# train_selfcond.py kann jetzt --schedule_steps, d.h. 1000 Schritte = exakt die ersten 1000 eines 5000er Plans.
#
# Drei Läufe, alle nur Control (p_self 0), je 1000 Schritte, Batch 256, bf16, vom Original-Checkpoint:
#   ref     alte v2-Daten (30/35/40 Vorgaben, 50k), lr 1e-4   -> Referenz, jetzt mit allen Metriken
#   lr2e-5  wie ref, aber lr 2e-5 (min 2e-6)                  -> hilft nur kleinere Lernrate?
#   c30     NEUE Daten: nur 30 Vorgaben (wie der Test), 300k  -> Verteilung + kein Mehrfachsehen
# Validierung: offizielle hard-Bretter 0..999 (Bretter 1000..1999 bleiben für den Schlusstest unberührt),
# dazu Verlust auf 1000 frisch generierten 30er-Rätseln (Trainingsverteilung).
# Danach: python colab/probe_summary.py  (gepaarter Vergleich, McNemar)
#
# Aufruf (Repo-Root):  STATE=/content/drive/MyDrive/ncm-colab/state bash colab/exp4_probe.sh
set -uo pipefail
cd "$(dirname "$0")/.."
STATE="${STATE:-$PWD/state}"
mkdir -p "$STATE" logs runs/exp4_probe
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

VRAM=$(python -c "import torch;print(int(torch.cuda.get_device_properties(0).total_memory/1024**3) if torch.cuda.is_available() else 0)")
if [ "$VRAM" -lt 38 ]; then
  echo "Diese Kurzvergleiche brauchen Batch 256 -> A100 (40 GB). Gefunden: ${VRAM} GB. Abbruch, nichts gerechnet."; exit 2
fi

step() {  # step <name> <cmd...>
  local n="$1"; shift
  if [ -f "$STATE/$n.done" ]; then echo "[skip] $n"; return 0; fi
  echo "== [$(date '+%F %T')] $n"
  if "$@" 2>&1 | tee "logs/$n.log"; then touch "$STATE/$n.done"; echo "[ok] $n"; else echo "[FEHLER] $n"; return 1; fi
}

step probe_data_c30  python experiments/sudoku_data.py --n 300000 --clues 30 --out data/sudoku/train_c30 --workers 8 --seed 777 || exit 1
step probe_data_val  python experiments/sudoku_data.py --n 1000 --clues 30 --out data/sudoku/valgen_c30 --workers 8 --seed 999 || exit 1

COMMON="--task hard --p_self 0 --steps 1000 --schedule_steps 5000 --bs 256 --bf16 --seed 0 --eval_every 250 \
        --n_val 1000 --val_offset 0 --val_gen_dir data/sudoku/valgen_c30"
step probe_ref    python experiments/train_selfcond.py $COMMON --train_dir data/sudoku/train_v2  --out runs/exp4_probe/ref    --lr 1e-4 --lr_min 1e-5 || exit 1
step probe_lr2e-5 python experiments/train_selfcond.py $COMMON --train_dir data/sudoku/train_v2  --out runs/exp4_probe/lr2e-5 --lr 2e-5 --lr_min 2e-6 || exit 1
step probe_c30    python experiments/train_selfcond.py $COMMON --train_dir data/sudoku/train_c30 --out runs/exp4_probe/c30    --lr 1e-4 --lr_min 1e-5 || exit 1

python colab/probe_summary.py | tee runs/exp4_probe/summary.md
echo "KURZVERGLEICH FERTIG"
