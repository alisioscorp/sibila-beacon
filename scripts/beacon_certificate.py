#!/usr/bin/env python3
"""
Sibila® Beacon - certified values of flash position for each 13-day window (paper, Sections 2.3 and 3.5).

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
The readers, attackers and
faulty-spot rule are those of beacon_pilot_analysis.py and beacon_pilot_followup.py, unchanged.

WINDOWS  27 Nov (pilot), 27 Aug, 27 May and 27 Feb 2026, 13 days each: 7 to train, 6 to score. A window is done once, when its data are complete.
SETS     credited cells only (faulty-spot rule set on the training days), cells of 0.0625 degrees:
         GOES full view (A2), Meteosat full view (A2), GOES in the area seen by both (A3), GOES and Meteosat outside that area (A2)
VALUES   average : mean score of the test days (not valid as h)
         guess   : -log2 of the mean probability of the best guess; valid for h whatever the true law (Prop. 3 i)
         hits    : how often the best guess was right, with its 99% upper limit
         mean q  : -log2 of the mean probability given to what happened, then with the 99% Azuma term added (Prop. 3 ii)
         by hour : the same mean for each hour of the test days; the lowest hour is given
         flashes : credited flashes per clock hour, all 13 days, hours with complete files only
         bits    : fewest flashes x h - 64, with h the lowest of guess, 99% hit limit and mean q with its term; 576 are needed
Outputs: data/certificate/cert_<first day>.json (never overwritten); data/reports/certificate_<UTC>.md with all windows done.
Usage:  beacon_certificate.py [--quick]      --quick: small samples, only to test that it runs; writes no result
"""
import argparse, json, shutil, subprocess, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
if "--help" in sys.argv or "-h" in sys.argv: print(__doc__); sys.exit()
import beacon_pilot_analysis as B
import beacon_pilot_followup as F

ROOT, TITLE, L8 = B.DATA, "Sibila Beacon - certificate by season", 8
RUNS = [("20261127", "pilot"), ("20260827", "season_20260827"), ("20260527", "season_20260527"), ("20260227", "season_20260227")]


class At:
    """makes the pilot readers, which look for <data>/pilot, read another folder"""
    def __init__(self, p): self.p = p
    def __truediv__(self, x): return self.p if x == "pilot" else ROOT / x


def complete(day, folder):
    d = datetime.strptime(day, "%Y%m%d"); p = ROOT / folder
    return [f for k in range(13) for f in [f"goes_flash_{d + timedelta(k):%Y%m%d}.npz"] + ([f"li_flash_{d + timedelta(k):%Y%m%d}.npz"] if k else []) if not (p / f).exists()]


def mean_q(pos, at, n_train, per_hour):
    """probability given by attacker `at` to the cell where each sampled test flash fell; hour of each flash"""
    gy, gx = B.grid(pos.lat, pos.lon, L8); tr = pos.pick(pos.days, n_train); P, lab = pos.comps(gy[tr], gx[tr], L8, tr); m = lab[:, 0] <= at; w = B.em(P[:, m], 200)
    hour = (pos.pub // 3600).astype(int); te = np.flatnonzero(pos.day >= B.NTRAIN); te = te[B.rng.permutation(te.size)]; o = te[np.argsort(hour[te], kind="stable")]; h = hour[o]
    s = np.r_[0, np.flatnonzero(np.diff(h)) + 1]; rank = np.arange(o.size) - np.repeat(s, np.diff(np.r_[s, o.size])); te = np.sort(o[rank < per_hour]); q = np.empty(te.size)
    for k in range(0, te.size, 20000):
        i = te[k:k + 20000]; Q, _ = pos.comps(gy[i], gx[i], L8, i); q[k:k + 20000] = np.minimum((Q[:, m] @ w) * pos.size(gy[i], gx[i], L8), 1)
    return q, hour[te]


def flashes_per_hour(g, keep):
    ok = g["valid"].reshape(-1, 6).all(1); return np.bincount((g["pub"][keep] // 3600).astype(int), minlength=B.NDAY * 24)[ok], int(ok.sum())


def window(day, folder, quick):
    B.D0 = F.D0 = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc); B.DATA = At(ROOT / folder); B.rng = F.rng = np.random.default_rng(int(day)); n, g1, ph = (6000, 60, 60) if quick else (60_000, 1500, 1500)
    B.log(f"{day}: loading"); G, L = B.load_goes(), B.load_li(); _, dG, _, iG = F.spots(G, L); _, dL, _, iL = F.spots(L, G); c3 = lambda g: F.cells(g, 3); tr = lambda g: np.unique(c3(g)[g["pub"] < B.NTRAIN * 86400])
    both = np.intersect1d(tr(G), tr(L)); bG, bL = np.isin(c3(G), both), np.isin(c3(L), both); J = {"first_day": day, "quick": quick, "rule": {"GOES": iG, "Meteosat": iL}, "sets": {}}
    for name, g, s, o, at in (("GOES, full view", G, ~dG, None, 2), ("Meteosat, full view", L, ~dL, None, 2), ("GOES, area seen by both", G, ~dG & bG, L, 3), ("GOES, outside that area", G, ~dG & ~bG, None, 2), ("Meteosat, outside that area", L, ~dL & ~bL, None, 2)):
        B.log(f"{day}: {name} ({int(s.sum()):,} flashes)"); pos = B.Positions(g, s, o); r = pos.run(dict(n=n, g=g1, it=200), (L8,), (L8,)); N, hours = flashes_per_hour(g, s)
        x = {"attacker": f"A{at}", "test_flashes": r["flashes_test"], "hours": hours, "fewest": int(N.min()), "p5": float(np.percentile(N, 5)), "median": float(np.median(N))}
        if "note" in r or f"A{at}" not in r["scales"]["0.0625"]: x["note"] = r.get("note", "attacker not available"); J["sets"][name] = x; continue
        a = r["scales"]["0.0625"][f"A{at}"]; q, hr = mean_q(pos, at, n, ph); eps = float(np.sqrt(np.log(100) / 2 / q.size)); lg = lambda v: float(-np.log2(v)); u, inv, c = np.unique(hr, return_inverse=True, return_counts=True); mh = np.bincount(inv, q) / c; full = c >= min(ph, 200)
        x.update(average=a["average"], guess=a["guess"], lowest=a["worst"], hit=a["hit"], hit_limit=B.hit_limit(a["hit"], a["n_guess"]), n_guess=a["n_guess"], n_q=int(q.size), mean_q=lg(q.mean()), mean_q_99=lg(q.mean() + eps), lowest_hour=lg(mh[full].max()) if full.any() else None, hours_scored=int(full.sum()))
        x["h"] = min(x["guess"], lg(x["hit_limit"]), x["mean_q_99"]); x["bits"] = x["fewest"] * x["h"] - 64; J["sets"][name] = x
    return J


def report(done, wait):
    f = lambda v, k=2: "-" if v is None else f"{v:,.{k}f}"; t = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    M = [f"# Sibila® Beacon: certified values by season {t}", "", f"Status: {'COMPLETE' if not wait else 'PARTIAL'}. Done: {', '.join(j['first_day'] for j in done)}. Waiting for data: {wait or 'none'}.", "", "Bits per flash at 0.0625 degrees, credited cells. Definitions are in the script header."]
    for j in done:
        d = datetime.strptime(j["first_day"], "%Y%m%d"); M += ["", f"## {d:%d %b} to {d + timedelta(12):%d %b %Y}", "", "Left out: " + "; ".join(f"{k} {r['cells_left_out']} cells, {100 * r['share_left_out']:.1f}% of flashes" for k, r in j["rule"].items()) + ".", "",
            "| Set | Attacker | Average | Guess | Hits (99% limit) | Mean q | Mean q, 99% | Lowest hour | h | Flashes per hour: fewest, P5, median | Bits per hour, fewest |", "|" + "---|" * 11]
        for n, x in j["sets"].items():
            fl = f"{x['fewest']:,}, {x['p5']:,.0f}, {x['median']:,.0f} ({x['hours']} h)"
            M.append(f"| {n} | {x['attacker']} | {x['note']} | | | | | | | {fl} | |" if "note" in x else f"| {n} | {x['attacker']} | {f(x['average'])} | {f(x['guess'])} | {100 * x['hit']:.1f}% ({100 * x['hit_limit']:.1f}%) | {f(x['mean_q'])} | {f(x['mean_q_99'])} | {f(x['lowest_hour'])} | {f(x['h'])} | {fl} | {f(x['bits'], 0)} |")
    p = ROOT / "reports" / f"certificate_{t}.md"; p.write_text("\n".join(M) + "\n")
    B.log(f"report: {p}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); quick = ap.parse_args().quick; out = ROOT / "certificate"; out.mkdir(exist_ok=True); done, wait, new = [], [], 0
    for day, folder in RUNS:
        p = out / f"cert_{day}.json"; miss = complete(day, folder)
        if p.exists() and not quick: done.append(json.loads(p.read_text())); continue
        if miss: wait.append(day); B.log(f"{day}: {len(miss)} files still missing"); continue
        j = window(day, folder, quick); new += 1
        if quick: print(json.dumps(j["sets"], indent=1)); return B.log("QUICK TEST DONE, no result written")
        p.write_text(json.dumps(j, indent=1)); done.append(j)
    if done and new: report(done, wait)


if __name__ == "__main__": main()
