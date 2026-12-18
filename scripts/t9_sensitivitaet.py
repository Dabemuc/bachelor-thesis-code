"""Sensitivität Normalannahme: Hauptaussagen mit t-Quantil (9 FG) statt z.

Liest die Pigeonhole-SE aus auswertung_cache/robustheit/ergebnisse.json (Notebook 06, Hauptmaß-Zeilen
reproduzieren Notebook 02 exakt) und rechnet die Intervalle Schätzwert ± q · SE mit q = z bzw. t_9
auf demselben Niveau (1 − 0,05/6). Keine neuen Ziehungen nötig, da nur das Quantil wechselt.
"""
import json, math, sys
from pathlib import Path
from statistics import NormalDist

def t_cdf_odd(t, nu):  # geschlossene Form für ungerade Freiheitsgrade
    th = math.atan(t / math.sqrt(nu)); c2 = math.cos(th) ** 2
    s, term = 1.0, 1.0
    for k in range(1, (nu - 1) // 2):
        term *= (2 * k) / (2 * k + 1) * c2; s += term
    if nu == 1: return 0.5 + th / math.pi
    return 0.5 + (th + math.sin(th) * math.cos(th) * s) / math.pi

def t_ppf(p, nu):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf_odd(mid, nu) < p else (lo, mid)
    return (lo + hi) / 2

assert abs(t_ppf(0.975, 9) - 2.2622) < 1e-3  # Tabellenwert
cache = Path(sys.argv[1]); rows = json.load(open(cache / "robustheit" / "ergebnisse.json"))
out = []
for r in rows:
    lvl = r["Niveau"]; p = 1 - (1 - lvl) / 2
    z = NormalDist().inv_cdf(p); t9 = t_ppf(p, 9)
    w, se = r["Wert"], r["SE"]
    lo_t, hi_t = w - t9 * se, w + t9 * se
    belegt_t = (hi_t < 0) if r["art"] == "e − s" else (lo_t > 0 if w > 0 else hi_t < 0)
    out.append(dict(variante=r["variante"], verfahren=r["verfahren"], art=r["art"], model=r["model"],
        Wert=w, SE=se, z=z, t9=t9, KI_z=[r["KI unten"], r["KI oben"]], KI_t9=[lo_t, hi_t],
        Abstand_in_SE=abs(w) / se, belegt_z=r["belegt"], belegt_t9=bool(belegt_t)))
json.dump(out, open(cache / "robustheit" / "t9_sensitivitaet.json", "w"), indent=1, ensure_ascii=False)
for o in out:
    print(f"{o['variante'][:24]:24} {o['verfahren']:9} {o['art']:12} {o['model'][:30]:30} "
          f"{o['Wert']:+.4f} SE {o['SE']:.5f} ({o['Abstand_in_SE']:6.1f} SE) z[{o['KI_z'][0]:+.4f};{o['KI_z'][1]:+.4f}] "
          f"t9[{o['KI_t9'][0]:+.4f};{o['KI_t9'][1]:+.4f}] belegt z/t9: {o['belegt_z']}/{o['belegt_t9']}")
print("z =", round(out[0]["z"], 4), " t9 =", round(out[0]["t9"], 4))
