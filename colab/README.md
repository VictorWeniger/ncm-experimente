# NCM-Experimente auf Google Colab (A100)

Faehrt den gesamten GPU-Satz einmal komplett durch und legt die Ergebnisse auf deinem
Google Drive ab. Robust gegen Colabs 12h-Session-Limit: jeder Schritt bekommt einen
`.done`-Marker auf Drive, nach einem Abbruch geht es beim ersten offenen Schritt weiter.

## Einmal einrichten (an deiner Seite)

1. Mit deinem Google-/Gmail-Konto auf https://colab.research.google.com einloggen.
2. Oben rechts auf deinen Namen -> **Pay As You Go** -> Units kaufen (100 Units ~10 EUR).
   Kein Abo noetig. Units verfallen erst nach ~90 Tagen.
   **100 Units reichen knapp** fuer den ganzen Satz (~13-18 A100-Stunden gegen ~12-17 noetige).
   Gehen sie aus: einfach nachkaufen und Zelle 4 neu starten -- der `.done`-Stand sorgt dafuer,
   dass es verlustfrei weitergeht.
3. `NCM_Colab.ipynb` hochladen: in Colab **Datei -> Notebook hochladen** -> diese Datei waehlen.
4. **Laufzeit -> Laufzeittyp aendern -> A100 GPU** auswaehlen.
   Keine A100 frei? **L4 (24 GB)** reicht auch (nur langsamer). T4 nur im Notfall -- OWT kann
   dort am Speicher scheitern.

## Ablauf (im Notebook)

Zellen der Reihe nach ausfuehren:

1. **Drive verbinden** -- einmal bestaetigen.
2. **Einrichten** -- klont das Repo, legt Drive-Ordner an, verknuepft sie.
3. **Bootstrap** -- NCM-Code, Pakete, Checkpoints/Daten (laedt nur, was fehlt).
4. **Alles rechnen** -- faehrt alle Experimente durch.

**Nach einem Abbruch** (Session getrennt, 12h vorbei): Zellen 1-3 kurz erneut laufen lassen
(sie sind idempotent, dauern dann nur Sekunden), dann Zelle 4 erneut starten. Erledigte
Schritte werden uebersprungen, der Rest laeuft weiter.

Der komplette Satz braucht grob 12-17 A100-Stunden, also meist **zwei Sessions**. Bei ~6
Units/Stunde sind das ~80-100 Units.

**Wichtig -- Units nicht verbrennen:** Wenn Zelle 4 `ALLES DURCH` zeigt (oder du pausieren
willst), **Zelle 5 ausfuehren** -- sie trennt die Laufzeit. Eine leerlaufende A100 verbraucht
sonst weiter Units.

**Units strecken:** Eine **L4** kostet nur ~1/4 der Units/Stunde und reicht fuer die meisten
Schritte (Exp 4, Suche, kleine Benchmarks). Nur OWT, Stufe 4 und der Merge brauchen die A100.
Du kannst also auf L4 starten und fuer die schweren Schritte die Laufzeit auf A100 umstellen --
Downloads und `.done`-Stand liegen auf Drive, der Wechsel kostet fast nichts.

## Ergebnisse

Alles liegt unter `MyDrive/ncm-colab/` (`results/`, `runs/`, `logs/`, `state/`).
Uebersicht: `results/bench/SUMMARY.md`. Zum Mac holen: Drive-Ordner herunterladen oder
die Google-Drive-App synchronisieren lassen.

## Dieselben Skripte auf einer gemieteten GPU (RunPod/Vast, ohne Colab)

```bash
git clone https://github.com/VictorWeniger/ncm-experimente.git
cd ncm-experimente
bash colab/bootstrap.sh          # Pakete, NCM-Code, Checkpoints
STATE=./state bash colab/run_all.sh
```

Ohne 12h-Limit laeuft das in einer Sitzung durch; die `.done`-Marker schaden nicht.

## Falls der Speicher knapp wird (L4/T4)

In `colab/run_all.sh` bei den betroffenen Schritten `--micro_bs` halbieren
(z.B. `--micro_bs 64` -> `32` -> `16`). Die `.done`-Marker der schon fertigen Schritte
bleiben erhalten.
