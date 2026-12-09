#!/usr/bin/env bash
# Faehrt den fehlenden/untertrainierten GPU-Teil der NCM-Experimente auf EINER GPU durch.
# Budget-bewusst: reduzierte Schritte, Wichtigstes zuerst, harter Zeit-Stopp bevor die Units alle sind.
# Idempotent (.done-Marker in $STATE). Nach Abbruch einfach wieder aufrufen -> es geht weiter.
# Erkennt die GPU automatisch: ohne bf16 (z.B. T4) wird fp32 genutzt; bei wenig VRAM kleinere Batches.
# Speicherhungrige LLM-Schritte (OWT, Benchmarks, Scoring, grosser Merge) sind "optional":
# scheitern sie an VRAM, wird nur gewarnt und weitergerechnet (kein .done -> spaeter auf A100/L4 nachholbar).
#
# Aufruf (aus Repo-Root):  STATE=/drive/state bash colab/run_all.sh
#
# Stellschrauben (Umgebungsvariablen):
#   BUDGET_H=12      Nach so vielen GPU-Stunden sauber anhalten.
#   STEPS=6000       Trainingsschritte fuer Stufe 4 / Merge (voll waere 20000).
#   N_EVAL=1000      Sudoku-Bretter in der Auswertung.
#   SEARCH_N=16      Suchbreite in Exp 8 (voll waere 32).
#   SEARCH_TASKS=hard   oder "hard medium".
#   FULL=1           Volle Fidelity: STEPS=20000, SEARCH_N=32, beide Tasks, alle Benchmarks neu.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
STATE="${STATE:-$REPO/state}"
mkdir -p "$STATE" logs results runs artifacts data
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BUDGET_H="${BUDGET_H:-12}"
STEPS="${STEPS:-6000}"
N_EVAL="${N_EVAL:-1000}"
SEARCH_N="${SEARCH_N:-16}"
SEARCH_TASKS="${SEARCH_TASKS:-hard}"
if [ "${FULL:-0}" = "1" ]; then
  STEPS=20000; SEARCH_N=32; SEARCH_TASKS="hard medium"
fi

# ===== GPU-Faehigkeiten erkennen (bf16? VRAM?) =====
GPU_NAME=$(python -c "import torch;print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" 2>/dev/null || echo CPU)
VRAM_GB=$(python -c "import torch;print(int(torch.cuda.get_device_properties(0).total_memory/1024**3) if torch.cuda.is_available() else 0)" 2>/dev/null || echo 0)
if python -c "import torch,sys;sys.exit(0 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 1)" 2>/dev/null; then
  BF16="--bf16"
else
  BF16=""
fi
# Kleinere Batches auf GPUs mit wenig VRAM (T4 = 16 GB); 0 = unbekannt -> konservativ wie viel VRAM
if [ "$VRAM_GB" -gt 0 ] && [ "$VRAM_GB" -le 17 ]; then
  LOWVRAM=1
  EXP4_BS=32; S4_MICRO=16; MERGE_MICRO=8; CPAR_MICRO=4; REF_BS=8
  EXP4_LR="--lr 1.5e-5" # bs 32 auf 15GB-T4 (bs 64 OOMt nach ~4000 Schritten); lr mit Batch skaliert (sonst 85->51%-Kollaps)
else
  LOWVRAM=0
  EXP4_BS=256; S4_MICRO=64; MERGE_MICRO=32; CPAR_MICRO=16; REF_BS=32
  EXP4_LR=""            # voller Batch 256 -> Default-Lernrate 1e-4
fi

START=$(date +%s)
check_budget() {
  local el=$(( ($(date +%s) - START) / 60 ))     # Minuten seit Start
  local lim=$(( BUDGET_H * 60 ))
  if [ "$el" -ge "$lim" ]; then
    echo
    echo "=== BUDGET-STOPP nach ~$((el/60))h $((el%60))min (Limit BUDGET_H=${BUDGET_H}h). ==="
    echo "Alles bereits Erledigte ist gesichert. Jetzt Zelle 5 ausfuehren (Rechenzeit stoppen)."
    echo "Weiterrechnen: Units nachkaufen, BUDGET_H hochsetzen, Zelle 4 neu starten."
    exit 0
  fi
}

run() {                                            # run <name> <cmd...>  -- Pflicht: Fehler haelt an
  local name="$1"; shift
  local marker="$STATE/$name.done"
  if [ -f "$marker" ]; then echo "[skip] $name"; return 0; fi
  check_budget
  echo "== [$(date '+%F %T')] $name"
  if "$@" 2>&1 | tee "logs/$name.log"; then
    touch "$marker"; echo "[ok]   $name"
  else
    echo "[FEHLER] $name -- angehalten. Problem pruefen, dann Zelle erneut starten."; exit 1
  fi
}

opt() {                                            # opt <name> <cmd...>  -- optional: Fehler ueberspringt
  local name="$1"; shift
  local marker="$STATE/$name.done"
  if [ -f "$marker" ]; then echo "[skip] $name"; return 0; fi
  check_budget
  echo "== [$(date '+%F %T')] $name (optional)"
  if "$@" 2>&1 | tee "logs/$name.log"; then
    touch "$marker"; echo "[ok]   $name"
  else
    echo "[WARN] $name fehlgeschlagen (vermutlich VRAM auf $GPU_NAME) -- uebersprungen, Rest laeuft weiter."
    echo "       Kein .done gesetzt -> spaeter auf A100/L4 nachholbar."
  fi
}

J="gpt2-large,HuggingFaceTB/SmolLM2-1.7B"
TR="--steps $STEPS --bs 64 --micro_bs $MERGE_MICRO"
VARS=baseline,loop_k3,loop_k6,loop_k0_t0.7,loop_k1_t0.7,loop_k3_t0.7,loop_k6_t0.7,sample2

echo ">>> GPU: $GPU_NAME (${VRAM_GB} GB) | bf16: ${BF16:-nein} | LOWVRAM=$LOWVRAM"
echo ">>> Modus: BUDGET_H=$BUDGET_H STEPS=$STEPS N_EVAL=$N_EVAL SEARCH_N=$SEARCH_N SEARCH_TASKS='$SEARCH_TASKS' FULL=${FULL:-0}"

# ===== Tier 1: Exp 4 -- Sudoku-Nachtraining (die Kern-Ergebnislücke, laeuft auch auf T4) =====
# v2: neue Trainingsdaten. Der alte Generator erzeugte nur Gitter EINER Aequivalenzklasse
# (Basismuster + Permutationen) -> Modell driftete von 85 % auf 39 %. Neue Marker/Ordner,
# damit die alten (fehlerhaften) Laeufe erhalten bleiben und nichts von Hand geloescht werden muss.
TRV2=data/sudoku/train_v2
run exp4v2_data       python experiments/sudoku_data.py --n 50000 --clues 30,35,40 --out "$TRV2" --workers 8
# Kurzer Check (1000 Schritte, konstante Lernrate): alte Daten fielen hier auf ~58 %.
# Erst wenn das Modell stabil bleibt (>= 80 %), werden die langen Trainings gestartet.
LRC=1e-4; [ "$LOWVRAM" = 1 ] && LRC=1.5e-5
run exp4v2_check bash -c "python experiments/train_selfcond.py --task hard --train_dir $TRV2 --out runs/v2_check --p_self 0.0 \
    --steps 1000 --eval_every 250 --bs $EXP4_BS --lr $LRC --lr_min $LRC $BF16 2>&1 | tee logs/v2_check.txt
  v=\$(grep -o 'gelöst [0-9.]*' logs/v2_check.txt | tail -1 | grep -o '[0-9.]*\$')
  echo \"\${v:-0}\" > $STATE/exp4v2_check.val; echo \"v2-Check: greedy gelöst \${v:-0} % nach 1000 Schritten\""
V2=$(cat "$STATE/exp4v2_check.val" 2>/dev/null || echo 0)
if awk "BEGIN{exit !(${V2:-0} >= 80)}"; then
  run exp4v2_train_ctrl python experiments/train_selfcond.py --task hard --train_dir "$TRV2" --out runs/v2_ctrl --p_self 0.0 --steps 5000 --bs "$EXP4_BS" $EXP4_LR $BF16
  run exp4v2_train_self python experiments/train_selfcond.py --task hard --train_dir "$TRV2" --out runs/v2_self --p_self 0.5 --steps 5000 --bs "$EXP4_BS" $EXP4_LR $BF16
  run exp4v2_eval_ctrl  python experiments/feedback_sudoku.py --task hard --n "$N_EVAL" --no_levels --variants "$VARS" --ckpt_dir runs/v2_ctrl --tag exp4v2-ctrl
  run exp4v2_eval_self  python experiments/feedback_sudoku.py --task hard --n "$N_EVAL" --no_levels --variants "$VARS" --ckpt_dir runs/v2_self --tag exp4v2-self
else
  echo "[WARN] v2-Check nur ${V2} % (< 80) -> Modell driftet weiter, Exp-4-Training uebersprungen (spart Units). Rest laeuft."
fi
run exp4_eval_base    python experiments/feedback_sudoku.py --task hard --n "$N_EVAL" --no_levels --variants "$VARS" --tag exp4-base

# ===== Tier 5 vorgezogen: Exp 8 -- Suche + Value (klein, laeuft sicher auf T4) =====
for T in $SEARCH_TASKS; do
  run "search_$T" python experiments/coarse_search.py --task "$T" --n "$N_EVAL" --n_cal 1000 --N "$SEARCH_N" --B 1,2,4,8,16 \
        --where top1,top2,top3,top4,top6,top9,all,low3,low6,low9 --bs "$REF_BS" --dump --tag "search-n$SEARCH_N"
  run "value_$T"  python experiments/train_value.py "results/sudoku-$T-search-n$SEARCH_N-dump.pt"
done

# ===== Tier 3: Stufe 4 -- NCM-Plan vs GPT-2 ohne Plan (gpt2-scale, optional bei wenig VRAM) =====
[ -f results/bench/tinystories/ncm.json ] || opt bench_ncm_ts python experiments/bench_ncm.py --task tinystories
for k in 0 3; do
  opt "stage4_train_k$k" python experiments/hybrid_stage4.py train --k "$k" --steps "$STEPS" --bs 64 --micro_bs "$S4_MICRO"
  opt "stage4_gen_k$k"   python experiments/hybrid_stage4.py gen --k "$k"
done
opt stage4_gen_teacher python experiments/hybrid_stage4.py gen --k 3 --teacher

# ===== Tier 4: Merge -- Plan-und-Schreib-Netze (gpt2-scale, optional bei wenig VRAM) =====
opt merge_train_B        python experiments/merge_arch.py train --arch B --k 3 $TR
opt merge_gen_B          python experiments/merge_arch.py gen   --arch B --k 3
opt merge_gen_D          python experiments/merge_arch.py gen   --arch D --k 3
opt merge_gen_D_randtrig python experiments/merge_arch.py gen   --arch D --k 3 --d_mode randtrig
opt merge_gen_D_rand     python experiments/merge_arch.py gen   --arch D --k 3 --d_mode rand
opt merge_train_C        python experiments/merge_arch.py train --arch C --k 3 $TR
opt merge_gen_C          python experiments/merge_arch.py gen   --arch C --k 3
opt merge_gen_C_long     python experiments/merge_arch.py gen   --arch C --k 3 --max_blocks 6 --tag long --n_samples 256 --seeds 42
opt merge_train_Cpar     python experiments/merge_arch.py train --arch C --k 12 --steps "$STEPS" --bs 64 --micro_bs "$CPAR_MICRO"
opt merge_gen_Cpar       python experiments/merge_arch.py gen   --arch C --k 12 --par
opt score_tinystories    python experiments/bench_score.py --task tinystories --judges "$J" --ref_bs "$REF_BS"

# ===== Tier 2 ans Ende: OWT -- der speicherhungrigste Benchmark (braucht eig. A100/L4) =====
opt bench_ncm_owt   python experiments/bench_ncm.py --task owt
opt score_owt       python experiments/bench_score.py --task owt --judges "$J" --ref_bs "$REF_BS"

# ===== Optional nur mit FULL=1: alle uebrigen Benchmarks neu statt Mac-Ergebnisse weiterzunutzen =====
if [ "${FULL:-0}" = "1" ]; then
  for t in lm1b-small; do opt "bench_ncm_$t" python experiments/bench_ncm.py --task "$t"; done
  opt bench_hybrid_ts   python experiments/bench_hybrid.py --task tinystories --rewriter Qwen/Qwen2.5-1.5B-Instruct --bs 64
  opt bench_hybrid_lm1b python experiments/bench_hybrid.py --task lm1b-small --lm gpt2 --rewriter Qwen/Qwen2.5-1.5B-Instruct --bs 64 \
        --variants llm_only,s1_rewrite,s1_rewrite_rand,s1_replace,s3_spec,s3_pick
  opt bench_ncm_xsum  python experiments/bench_ncm.py --task xsum --N 8
  opt bench_ncm_wmt14 python experiments/bench_ncm.py --task wmt14 --N 8
  for t in lm1b-small xsum wmt14; do opt "score_$t" python experiments/bench_score.py --task "$t" --judges "$J" --ref_bs "$REF_BS"; done
fi

# ===== Report =====
run report python experiments/bench_report.py

echo
echo "================  ALLES DURCH  ================"
echo "Jetzt Zelle 5 ausfuehren (Rechenzeit stoppen)!  Ergebnisse: results/  (results/bench/SUMMARY.md)"
echo "Hinweis: Mit [WARN] uebersprungene Schritte (z.B. OWT/Merge auf T4) spaeter auf A100/L4 nachholen -- Zelle 4 setzt dort fort."
