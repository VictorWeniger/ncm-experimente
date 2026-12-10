"""Tabelle + gepaarter Vergleich der Exp-4-Kurzläufe (runs/exp4_probe/*)."""
import json, math, os, sys

base = sys.argv[1] if len(sys.argv) > 1 else "runs/exp4_probe"
runs = sorted(d for d in os.listdir(base) if os.path.exists(os.path.join(base, d, "val_vecs.json")))


def mcnemar(a, b):
    """exakter zweiseitiger McNemar-Test (Binomial auf den Brettern, wo genau einer löst)."""
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return n01, n10, min(p, 1.0)


data = {}
for r in runs:
    log = json.load(open(os.path.join(base, r, "log.json")))
    vv = json.load(open(os.path.join(base, r, "val_vecs.json")))
    ev = {e["step"]: e for e in log if "val_solved" in e}
    data[r] = (ev, {int(k): v for k, v in vv["vecs"].items()})

print(f"Validierung: offizielle hard-Bretter (n={len(next(iter(data.values()))[1][0])}), Stand nach den letzten Schritten\n")
print("| Lauf | Schritt | gelöst % | Δ zum Start (gepaart, p) | Zellen % | Regelverstöße/Brett | Verlust offiziell | Verlust generiert |")
print("|---|---|---|---|---|---|---|---|")
for r, (ev, vecs) in data.items():
    last = max(ev)
    e, e0 = ev[last], ev[0]
    n01, n10, p = mcnemar(vecs[0], vecs[last])
    d = e["val_solved"] - e0["val_solved"]
    print(f"| {r} | {last} | {e['val_solved']:.1f} | {d:+.1f} (−{n01}/+{n10}, p={p:.3f}) | {e['val_cell_acc']:.2f} | "
          f"{e['val_violations']:.2f} | {e['val_nll']:.4f} (Start {e0['val_nll']:.4f}) | "
          f"{e.get('gen_nll', float('nan')):.4f} (Start {e0.get('gen_nll', float('nan')):.4f}) |")
if "ref" in data:
    print("\nGepaart gegen ref (gleiche Bretter, gleicher Schritt):")
    ev_r, vec_r = data["ref"]
    for r, (ev, vecs) in data.items():
        if r == "ref":
            continue
        s = max(set(ev) & set(ev_r))
        n01, n10, p = mcnemar(vec_r[s], vecs[s])
        print(f"  {r} vs ref @ {s}: {ev[s]['val_solved'] - ev_r[s]['val_solved']:+.1f} Punkte "
              f"(nur ref löst {n01}, nur {r} löst {n10}, p={p:.3f})")
print("\nLesart: 'Verlust generiert' fällt, 'Verlust offiziell' steigt -> Verschiebung zwischen Trainings- und Testverteilung.\n"
      "Beide fallen, aber gelöst % sinkt -> Trainingsziel passt nicht zum Lösen (Ziel-Fehlanpassung).")
