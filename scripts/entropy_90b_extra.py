#!/usr/bin/env python3
"""
Sibila® Beacon - spread, restart and season tests of the lightning min-entropy (NIST SP 800-90B, non-IID track).

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Reuses entropy_90b.py (day caches, low-8-bit extraction, the NIST runner) and beacon_common.
  T1 Spread (non-parametric). Consecutive days per source, in time order, cut into disjoint blocks of 1,000,000 samples;
     each block through ea_non_iid. Reported: number of blocks, median, interquartile range, minimum, maximum.
     No distribution is assumed; blocks keep the dependence inside them.
  T2 Restart test (SP 800-90B section 3.1.4). Restart matrix = 1,000 windows x the first 1,000 flashes of each window
     (windows with at least 1,000 flashes, in time order), through ea_restart with H_I = the median T1 value. Reported:
     sanity check pass/fail and min(H_r, H_c, H_I). Caveat: only windows with >= 1,000 flashes qualify.
  T3 Season. Two days in each of March, June and September 2026 per source: one block of 1,000,000 samples per season
     and the flashes per window. If a day is not available (e.g. not in the archive), it is reported as such.
  T4 Flashes per window: 5th percentile with its 95 % distribution-free confidence interval (binomial order
     statistics), per period. Conservative per-window bound = minimum T1 value x lower end of that interval.
  Also: Meteosat time XOR radiance recomputed with the 1 ms time (the 0.1 ms version is kept for comparison).
Outputs (never overwritten): data/reports/entropy_90b_extra_<UTC>.md and .json; NIST outputs in
data/entropy_90b/runs_extra/<UTC>/. A marker data/entropy_90b/extra_done_<config>.txt says that a set of tests is done.

The LI day files each hold the boundary product of the neighbouring day (the day search returns
products overlapping the day), so a stream of consecutive days contained each boundary product twice. NIST's
longest-repeated-substring estimator then scored every block spanning two days at ~0.003-0.006 bits/sample
(repeats of 5,400-11,417 samples in exactly those blocks). load() now drops the
first product of a day when it is identical (all variables) to the last product of the previous day, and every block's
LRS length is reported, with blocks flagged when a repeat of 1,000 or more samples remains. The beacon itself is not
affected: its fetch keeps products whose sensing start lies in [window start, window end).
Usage:  entropy_90b_extra.py [--li-only] [--li-run D1 D2]   |   --force reruns even if the marker exists
ETA: about 5-10 min per new GOES or LI day (12 + 12 days, 4 already cached) and under a minute per NIST run
(about 110 runs, restart runs a few minutes each): 4-6 h in total.
"""
import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beacon_common as bc  # noqa: E402
import entropy_90b as e9  # noqa: E402

RESTART = bc.REPO / "tools" / "nist90b" / "ea_restart"
N = e9.N_SAMPLES

GOES_SEL = ["flash_time_offset_of_first_event", "flash_lat", "flash_lon", "time_xor_energy"]
LI_SEL = ["t_1ms", "latitude", "longitude", "radiance", "t1ms_xor_radiance", "t0p1ms_xor_radiance"]
GOES_RESTART = ["time_xor_energy", "flash_time_offset_of_first_event"]
DEDUP: dict = {}           # boundary products dropped per source in the last load()
LI_RESTART = ["latitude", "t1ms_xor_radiance"]


def days(a: str, b: str) -> list[str]:
    d0, d1 = date.fromisoformat(a), date.fromisoformat(b)
    return [str(d0 + timedelta(days=i)) for i in range((d1 - d0).days + 1)]


def load(src: str, ds: list[str]) -> tuple[dict, list[np.ndarray], list[str]]:
    """variables concatenated in time order, the per-window counts, and the days that could not be read"""
    parts, missing = [], []
    for d in ds:
        try:
            parts.append(np.load(e9.glm_day(date.fromisoformat(d)) if src == "goes" else e9.li_day(date.fromisoformat(d))))
        except (Exception, SystemExit) as e:
            missing.append(f"{d} ({type(e).__name__}: {str(e)[:80]})"); bc.log(f"{src} {d}: not available ({e})")
    if not parts:
        return {}, [], missing
    if src == "goes":
        v = {k: np.concatenate([p[k] for p in parts]) for k in e9.GLM_VARS}
        v["time_xor_energy"] = v["flash_time_offset_of_first_event"] ^ v["flash_energy"]
        counts = [p["per_window"] for p in parts]
    else:
        cols = ["t_0p1ms", "t_1ms"] + e9.LI_INT_VARS
        parts = [{k: p[k] for k in cols + ["per_product"]} for p in parts]
        dropped = 0
        for i in range(1, len(parts)):
            prev, cur = parts[i - 1], parts[i]
            lp, fp = int(prev["per_product"][-1]), int(cur["per_product"][0])
            if lp == fp and lp > 0 and all(np.array_equal(prev[k][-lp:], cur[k][:fp]) for k in cols):
                for k in cols:
                    cur[k] = cur[k][fp:]
                cur["per_product"] = cur["per_product"][1:]; dropped += 1
        DEDUP[src] = dropped; bc.log(f"li: dropped {dropped} duplicated boundary products")
        v = {k: np.concatenate([p[k] for p in parts]) for k in cols}
        v["t1ms_xor_radiance"] = v["t_1ms"] ^ v["radiance"]
        v["t0p1ms_xor_radiance"] = v["t_0p1ms"] ^ v["radiance"]
        counts = [p["per_product"] for p in parts]
    return v, counts, missing


def p05_ci(x: np.ndarray, q: float = 0.05, conf: float = 0.95) -> dict:
    """5th percentile and its distribution-free CI from binomial order statistics"""
    x = np.sort(np.asarray(x)); n = x.size
    if n < 60:
        return {"n_windows": int(n), "p05": float(np.percentile(x, 5)) if n else None, "ci95": None}
    cdf, c = [], 0.0
    for k in range(n + 1):
        c += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                      + k * math.log(q) + (n - k) * math.log1p(-q)); cdf.append(c)
    a = (1 - conf) / 2
    r = max([k for k in range(1, n + 1) if cdf[k - 1] <= a] or [1])
    s = min([k for k in range(1, n + 1) if cdf[k - 1] >= 1 - a] or [n])
    return {"n_windows": int(n), "p05": float(np.percentile(x, 5)), "median": float(np.median(x)),
            "ci95": [float(x[r - 1]), float(x[s - 1])], "share_empty": float((x == 0).mean())}


def spread(src: str, v: dict, sel: list[str], rundir: Path) -> dict:
    out = {}
    for k in sel:
        a = v[k]; nb = a.size // N; hs = []
        lrs = []
        for b in range(nb):
            r = e9.run_90b(f"{src}_{k}_b{b}", a[b * N:(b + 1) * N], rundir)
            if r.get("h_min_bits_per_sample") is not None:
                hs.append(r["h_min_bits_per_sample"])
            m = re.search(r"Literal LRS Estimate: u = \d+, v = (\d+)", (rundir / f"{src}_{k}_b{b}.txt").read_text())
            lrs.append(int(m.group(1)) if m else None)
        h = np.array(hs)
        out[k] = {"blocks": int(h.size), "values": [round(x, 6) for x in hs], "lrs_v": lrs,
                  "blocks_with_repeat_ge_1000": [b for b, v in enumerate(lrs) if v is not None and v >= 1000]}
        if h.size:
            out[k].update({"median": float(np.median(h)), "q25": float(np.percentile(h, 25)),
                           "q75": float(np.percentile(h, 75)), "min": float(h.min()), "max": float(h.max())})
        bc.log(f"T1 {src} {k}: {out[k]}")
    return out


def restart(src: str, v: dict, counts: list[np.ndarray], k: str, h_i: float, rundir: Path) -> dict:
    if not RESTART.exists():
        return {"status": "ea_restart not built"}
    c = np.concatenate(counts); start = np.concatenate([[0], np.cumsum(c)[:-1]])
    rows = [v[k][s:s + 1000] for s, n in zip(start, c) if n >= 1000][:1000]
    if len(rows) < 1000:
        return {"status": f"only {len(rows)} windows with >= 1,000 flashes (need 1,000)"}
    f = rundir / f"restart_{src}_{k}.bin"; np.stack(rows).astype(np.uint8).tofile(f)
    r = subprocess.run([str(RESTART), "-n", "-v", f.name, "8", f"{h_i:.6f}"], cwd=rundir,
                       capture_output=True, text=True, timeout=14400)
    txt = r.stdout + r.stderr; (rundir / f"restart_{src}_{k}.txt").write_text(txt); f.unlink()
    g = lambda pat: (lambda m: float(m.group(1)) if m else None)(re.search(pat, txt))
    return {"status": "ok" if r.returncode == 0 else f"rc={r.returncode}", "h_i": h_i,
            "sanity_check": "passed" if re.search(r"(?i)sanity check passed|validation test passed", txt)
            else ("failed" if re.search(r"(?i)fail", txt) else "see tool output"),
            "h_r": g(r"H_r:\s*([0-9.]+)"), "h_c": g(r"H_c:\s*([0-9.]+)"),
            "h_final": g(r"min\(H_r, H_c, H_I\):\s*([0-9.]+)")}


def main() -> None:
    ap = argparse.ArgumentParser(description=bc.HEADER + "\n\n" + __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goes-run", nargs=2, default=["2026-11-27", "2026-12-04"])
    ap.add_argument("--li-run", nargs=2, default=["2026-11-29", "2026-12-05"])
    ap.add_argument("--seasons", nargs="*", default=["2026-03-15", "2026-06-15", "2026-09-15"],
                    help="first of two consecutive days per season")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--li-only", action="store_true", help="rerun only the Meteosat T1, T2 and T4 (no GOES, no seasons)")
    a = ap.parse_args()
    cfg = f"{a.goes_run[0]}_{a.goes_run[1]}_{a.li_run[0]}_{a.li_run[1]}_{'_'.join(a.seasons)}".replace("-", "")
    if a.li_only:
        cfg = f"lionly_v2_{a.li_run[0]}_{a.li_run[1]}".replace("-", ""); a.seasons = []
    marker = e9.WORK / f"extra_done_{cfg}.txt"
    if marker.exists() and not a.force:
        bc.log(f"already done ({marker.read_text().strip()}); nothing to do"); return
    if not e9.TOOL.exists():
        raise SystemExit(f"NIST tool not found at {e9.TOOL}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rundir = e9.WORK / "runs_extra" / stamp; rundir.mkdir(parents=True)
    res = {"computed_utc": stamp, "goes_run": a.goes_run, "li_run": a.li_run, "seasons": a.seasons,
           "tool": f"NIST ea_non_iid / ea_restart, {e9.N_SAMPLES:,} samples per block, 8 bits/symbol"}

    runs = (("goes", a.goes_run, GOES_SEL, GOES_RESTART), ("li", a.li_run, LI_SEL, LI_RESTART))
    for src, rng, sel, rsel in (runs[1:] if a.li_only else runs):
        v, counts, missing = load(src, days(*rng))
        if not v:
            res[src] = {"missing_days": missing}; continue
        t1 = spread(src, v, sel, rundir)
        t4 = p05_ci(np.concatenate(counts))
        t2 = {k: restart(src, v, counts, k, t1[k].get("median", 0.0), rundir) for k in rsel if t1.get(k, {}).get("blocks")}
        cons = {k: round(t1[k]["min"] * t4["ci95"][0], 1) for k in sel if t1[k].get("blocks") and t4.get("ci95")}
        res[src] = {"missing_days": missing, "dropped_boundary_products": DEDUP.get(src, 0),
                    "samples": {k: int(v[k].size) for k in sel}, "T1_spread": t1,
                    "T2_restart": t2, "T4_flashes_per_window": t4, "conservative_bits_per_window": cons}
        del v

    res["T3_season"] = {}
    for s in a.seasons:
        d = days(s, str(date.fromisoformat(s) + timedelta(days=1))); row = {}
        for src, sel in (("goes", GOES_SEL), ("li", LI_SEL)):
            v, counts, missing = load(src, d)
            if not v:
                row[src] = {"missing_days": missing}; continue
            hs = {k: e9.run_90b(f"season_{s}_{src}_{k}", v[k], rundir) for k in sel}
            row[src] = {"missing_days": missing, "flashes_per_window": p05_ci(np.concatenate(counts)),
                        "h_min_bits_per_sample": {k: r.get("h_min_bits_per_sample", r["status"]) for k, r in hs.items()}}
            del v
        res["T3_season"][s] = row

    rep = bc.DATA / "reports"; rep.mkdir(parents=True, exist_ok=True)
    (rep / f"entropy_90b_extra_{stamp}.json").write_text(json.dumps(res, indent=1) + "\n")
    L = [f"# Lightning min-entropy{' (Meteosat rerun, boundary duplicates removed)' if a.li_only else ''} - follow-up NIST SP 800-90B tests on lightning min-entropy ({stamp})", "",
         f"Script: scripts/entropy_90b_extra.py. {res['tool']}. GOES-19 {a.goes_run[0]} to {a.goes_run[1]} "
         f"(quality flag 0); Meteosat LI {a.li_run[0]} to {a.li_run[1]}. Seasons: two days from {', '.join(a.seasons)}.", "",
         "## T1 spread across disjoint blocks (bits per sample, non-parametric)", "",
         "| Source | Variable | Blocks | Median | IQR | Min | Max | Blocks with a repeat >= 1,000 samples |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for src in ("goes", "li"):
        for k, t in res.get(src, {}).get("T1_spread", {}).items():
            if t.get("blocks"):
                L.append(f"| {src} | {k} | {t['blocks']} | {t['median']:.4f} | {t['q25']:.4f}-{t['q75']:.4f} | {t['min']:.4f} | {t['max']:.4f} | {t['blocks_with_repeat_ge_1000'] or 'none'} |")
    L += ["", "## T2 restart test", "", "| Source | Variable | Sanity check | H_r | H_c | H_I | min(H_r, H_c, H_I) | Status |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for src in ("goes", "li"):
        for k, t in res.get(src, {}).get("T2_restart", {}).items():
            L.append(f"| {src} | {k} | {t.get('sanity_check', '')} | {t.get('h_r', '')} | {t.get('h_c', '')} | {t.get('h_i', '')} | {t.get('h_final', '')} | {t['status']} |")
    L += ["", "## T4 flashes per 10-min window and conservative bound per window", ""]
    for src in ("goes", "li"):
        r = res.get(src, {})
        L.append(f"- {src}: dropped duplicated boundary products {r.get('dropped_boundary_products', 0)}; {json.dumps(r.get('T4_flashes_per_window'))}; conservative bits per window "
                 f"(min block value x lower 95 % limit of the 5th percentile): {json.dumps(r.get('conservative_bits_per_window'))}; "
                 f"missing days: {r.get('missing_days')}")
    L += ["", "## T3 season (one block of 1,000,000 samples per season and source)", "", "```", json.dumps(res["T3_season"], indent=1), "```", "",
          "Labels: all values are measurements by NIST's tools on these samples (evidence). Per-window bounds assume the per-sample "
          "value holds for every sample in the window (SP 800-90B credit per sample). Variables are not added together: each stands alone."]
    md = rep / f"entropy_90b_extra_{stamp}.md"; md.write_text("\n".join(L) + "\n")
    marker.write_text(f"report {md.name}\n")
    bc.log(f"report {md}")


if __name__ == "__main__":
    main()
