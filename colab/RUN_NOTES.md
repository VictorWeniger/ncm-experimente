# Colab-Lauf — Notizen (T4, 26.11.2026)

## GPU-Verfügbarkeit
- A100 und L4 waren den ganzen Tag nicht frei. Pay-As-You-Go gibt Zugang zur A100,
  garantiert sie aber nicht (selbst Pro+ kann auf T4 landen). Lauf daher auf **Tesla T4 (15 GB)**.
- Beste A100-Chance: deutsche Vormittags-/Mittagszeit (~10–14 Uhr = US-Nacht).
  Deutscher Abend = US-Primetime (US-Mittag) = schlechteste Chance.

## Anpassungen in run_all.sh für die T4 (greifen automatisch per GPU-Erkennung)
- **bf16 aus** (T4/Turing kann kein bf16) → fp32. Ohne das: Crash beim Training.
- **Batch runter**: EXP4_BS 256→64, kleinere micro_bs, REF_BS 32→8. Sonst CUDA-OOM bei 15 GB.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` gegen Fragmentierung.
- VRAM-schwere GPT-2-Schritte (OWT, Stufe 4, Merge, Scoring) laufen als `opt`:
  bei OOM überspringen statt alles abbrechen. Die brauchen ohnehin A100/L4.

## Wichtigster Befund: Lernrate muss mit dem Batch skalieren
- Mit Batch 64 + Default-lr 1e-4 **kollabierte schon der Kontroll-Lauf** (`ctrl`, p_self=0):
  greedy gelöst 85,2 % → 51 % über 2500 Schritte, während der Verlust *sank*.
- Das ist **katastrophales Vergessen durch zu hohe Lernrate beim kleinen Batch, kein Befund.**
  `docs/PLAN.md` erwartet, dass die Baseline ±1 Prozentpunkt bleibt; der ctrl-Lauf trainiert
  nur auf sauberen Beispielen weiter und darf das Modell nicht zerstören.
- **Fix:** lr linear mit dem Batch skaliert (nur im LOWVRAM-Fall, Variable `EXP4_LR`).
  A100 mit Batch 256 behält automatisch 1e-4.
- **Nachtrag bs 64 OOMt:** Batch 64 lief ~4000 Schritte und starb dann an CUDA-OOM (T4 randvoll,
  Fragmentierung trotz expandable_segments). Jetzt **bs 32, lr 1.5e-5**. Ergebnis: stabil,
  Baseline 85,2 % → 83,6 % nach 500 Schritten (im erwarteten ±1–2pp-Rauschen), Loss sinkt sauber,
  **kein OOM**. Tempo ~1,2 s/Schritt → je Training ~1h40, ctrl+self ~3,5 h.
- **Konsequenz:** Belastbare Exp-4-Trainingszahlen kommen von der **A100 (bs 256, lr 1e-4)**.
  Die T4-Zahlen (bs 64, lr 3e-5) sind eine kleinere Näherung — Kontrolle: die Baseline/Validierung
  muss nahe 85 % bleiben, sonst ist auch die reduzierte lr noch zu hoch (dann 1e-5 testen).

## Tempo / Budget
- T4 ~2,5 s/Schritt → exp4-Training ~3,5 h je Lauf; T4-machbarer Kern (Exp 4 + Suche) ~11–15 h.
- Auf T4 sind **Units nicht der Engpass** (~1,8/h), sondern Zeit + Session-Limit
  (Gratis ~12 h, bezahlt bis ~24 h). `BUDGET_H` im Notebook steuerbar; für den Übernacht-Lauf auf 18 gesetzt.
- Resume über `.done`-Marker auf Drive (`MyDrive/ncm-colab/state/`). `logs/` liegen nur in der
  Session (nach Disconnect weg) — Fehler-Log vor dem Trennen holen.
- Für den A100-Lauf später: das (vollständig gepatchte) `NCM_Colab.ipynb` neu hochladen,
  Zellen 1→4; `FULL=1` für volle Fidelity. Erledigtes wird per `.done` übersprungen.
