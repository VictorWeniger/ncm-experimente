# Ergebnisse T4-Colab-Lauf (Stand 28.11.2026)

Ergebnisse des auf der Tesla T4 durchgelaufenen GPU-Satzes. Die Rohdaten liegen auf
Google Drive unter `MyDrive/ncm-colab/results/` (bzw. `runs/` für Checkpoints), der
Fortschritt als `.done`-Marker unter `MyDrive/ncm-colab/state/`.

**Wichtige Einordnung:** Das sind **T4-Zahlen mit reduziertem Training** (bs 32, lr 1.5e-5
statt bs 256, lr 1e-4) und n=1000 je Auswertung (≈ ±1pp Rauschen). Die Muster sind robust,
belastbare Trainingszahlen kommen erst vom A100-Lauf mit vollem Batch.

## Experiment 4 — Sudoku self-conditioning (base / ctrl / self)

Alle drei Checkpoints auf `sudoku-hard`, n=1000 je Variante. `base` = Originalmodell,
`ctrl` = Weitertraining mit p_self=0, `self` = Weitertraining mit p_self=0.5.
Zahlen sind gelöst % (`baseline` = greedy, `loop_*` = Feedback-Decoding, `_t0.7` = mit
Temperatur). Dateien: `results/sudoku-hard-exp4-{base,ctrl,self}.json`.

| Variante      | base | ctrl | self | self−base | self−ctrl |
|---------------|------|------|------|-----------|-----------|
| baseline      | 84.3 | 82.2 | 84.4 |      +0.1 |      +2.2 |
| loop_k3       | 84.9 | 83.4 | 85.6 |      +0.7 |      +2.2 |
| loop_k6       | 85.5 | 83.8 | 86.2 |      +0.7 |      +2.4 |
| loop_k0_t0.7  | 89.0 | 88.1 | 89.1 |      +0.1 |      +1.0 |
| loop_k1_t0.7  | 89.4 | 88.0 | 88.4 |      −1.0 |      +0.4 |
| loop_k3_t0.7  | 89.2 | 88.0 | 88.8 |      −0.4 |      +0.8 |
| loop_k6_t0.7  | 87.5 | 85.2 | 86.6 |      −0.9 |      +1.4 |
| sample2       | 86.8 | 84.6 | 86.7 |      −0.1 |      +2.1 |

Bestwert insgesamt: `base` mit `loop_k1_t0.7` = **89.4 %**.

### Befunde

1. **Nachtraining bringt bei der Lösungsrate nichts dazu.** `ctrl` ist in allen 8 Varianten
   am schlechtesten (1,0–2,4pp unter `base`). Stures Weitertrainieren auf sauberen Beispielen
   schadet leicht (Drift vom Optimum). Dass das über alle Varianten gilt, macht es glaubwürdig,
   nicht Rauschen.
2. **self ≈ base, und self schlägt ctrl überall.** self−base liegt zwischen −1,0 und +0,7
   (im Rauschbereich bei n=1000). self−ctrl ist immer positiv (+0,4 bis +2,4). Die
   self-conditioning-Beimischung verhindert die ctrl-Degradation, bringt aber keinen
   Netto-Gewinn gegenüber dem Originalmodell.
3. **Der Hebel ist das Loop-Decoding mit Temperatur (t=0.7): ~+5pp** über alle Checkpoints
   (~84–86 → ~88–89). **Flache Loops sind am besten**; ab k6 fällt es wieder ab
   (base 87,5, self 86,6). Mehr Rückkopplungstiefe hilft nicht.

**Fazit:** Der Gewinn liegt im Inferenz-Decoding, nicht im Training. self-conditioning ist
nur als Schutz gegen Degradation beim Weitertrainieren wertvoll.

## Experiment 8 — grobe Suche + Value-Netz

`search_hard` (N=16, task hard, 1000 Test + 1000 Kalibrier, where-Sweep über
top1…low9) und `value_hard` sind beide durchgelaufen. Volle Per-where-Tabelle und
die Value-Metriken in den Drive-Dateien (`results/sudoku-hard-search-n16*.json`,
`results/sudoku-hard-search-n16-dump.pt`).

Beobachtung aus dem `[top1]`-Block (repräsentativ):

- Greedy 84,3 %. Abdeckung (irgendein Kandidat richtig) 85,4 %, Oracle-Decke ebenfalls ~85,4 %.
- Teilbewertungs-AUROC: `gen_llR` **0,953** (trennt gut), `prior` 0,650, `dec` 0,497 (≈ Zufall, nutzlos).
- Bester echter Regel-Wert ~85,3 (`fill_B16`, `rand_B8`), also ~+1pp über greedy.

**Befund:** Bei N=16 auf *hard* ist in der Kandidatenauswahl wenig Luft — die Oracle-Decke
liegt nur ~1pp über greedy. `gen_llR` ist der brauchbare Scorer, `dec` bringt nichts.
Interessanter wird das evtl. mit größerem N (A100, FULL) oder bei den `low*`-Blöcken.

## Gebannt vs. offen

**Gesichert auf Drive (T4, fertig):**
Exp 4 (data, Training ctrl+self, Eval base+ctrl+self), `search_hard`, `value_hard`,
sowie als Bonus `bench_ncm_ts` (TinyStories), `stage4_train_k0`, `stage4_gen_k0`.

**Offen, braucht A100/L4:**
stage4 k3 + teacher, alle merge-Architekturen, OWT-Benchmark, Scoring, der volle Report
(`SUMMARY.md` ist nur ein GPT-2-Benchmark-Aggregat und ohne Scoring leer/alt) — plus die
belastbaren exp4-Trainingszahlen mit bs 256 und die Suche mit größerem N.

Weiterführen: Laufzeittyp auf A100/L4, Zellen 1→2→3→4, `.done` setzt am ersten offenen
Schritt fort; `FULL=1` für volle Fidelity.
