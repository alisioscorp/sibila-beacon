#!/usr/bin/env python3
"""
Sibila® Beacon - min-entropy of candidate lightning variables with NIST's own SP 800-90B tool,
non-IID track (no independence between samples is assumed).

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
What it does
  1. GOES-19 GLM: for each requested UTC day, downloads the day's files from noaa-goes19 and keeps, per quality-flag-0
     flash, the low 8 bits of each candidate variable as stored in the file (raw integers; for floating-point variables
     the low 8 bits of their IEEE bit pattern, flagged as such): time offset, energy, latitude, longitude, area.
     Cached per day in data/entropy_90b/glm_vars_<YYYYMMDD>.npz (with the flash count per 10-minute window).
  2. Meteosat MTG Lightning Imager (EO:EUM:DAT:0691): for each requested UTC day, downloads the day's products (all
     at least 1 h old) and keeps, per flash, the low 8 bits of: flash_time in 0.1 ms and in 1 ms units, radiance,
     footprint, duration, latitude, longitude, number of events. Cached in data/entropy_90b/li_vars_<YYYYMMDD>.npz.
     The time resolution actually present is measured and reported.
  3. Combinations, published here so anyone can recompute them: GOES time XOR energy; LI time (0.1 ms) XOR radiance.
  4. For every variable: the first 1,000,000 samples in time order go to NIST's ea_non_iid (initial estimate, 8 bits per
     symbol); the result is min(H_original, 8 x H_bitstring) in bits per sample.
  5. Per 10-minute window: samples per window (median, 5th percentile) x that bound. No independence is assumed, because
     the non-IID estimators already charge for dependence in the sequence (SP 800-90B section 6.3).
Outputs (never overwritten): data/reports/entropy_90b_<UTC>.md and .json; NIST outputs in data/entropy_90b/runs/<UTC>/;
NIST's program ea_non_iid (github.com/usnistgov/SP800-90B_EntropyAssessment, version 1.1.8) must be in tools/nist90b/.

Usage:  entropy_90b.py --glm-days 2026-12-02 2026-12-04 --li-days 2026-12-05
Defaults: GOES the two UTC days ending 2 days ago; LI the UTC day ending 1 day ago.
ETA: about 10 min per GOES day, 5-15 min per LI day, under a minute per NIST run (11 variables).
"""
import argparse
import concurrent.futures as cf
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beacon_common as bc  # noqa: E402

TOOL = bc.REPO / "tools" / "nist90b" / "ea_non_iid"
WORK = bc.DATA / "entropy_90b"
N_SAMPLES = 1_000_000


def low8(v) -> tuple[np.ndarray, str]:
    """low 8 bits of a NetCDF variable as stored (raw integers; IEEE bit pattern for floats)"""
    v.set_auto_maskandscale(False)
    a = np.asarray(v[:]).ravel()
    if np.issubdtype(a.dtype, np.integer):
        return (a.astype(np.int64) & 0xFF).astype(np.uint8), f"raw {a.dtype}"
    if a.dtype == np.float32:
        return (a.view(np.uint32) & 0xFF).astype(np.uint8), "float32 bit pattern"
    return (a.astype(np.float64).view(np.uint64) & 0xFF).astype(np.uint8), "float64 bit pattern"


# --------------------------------------------------------------------------------------------- GOES-19 GLM
GLM_VARS = ["flash_time_offset_of_first_event", "flash_energy", "flash_lat", "flash_lon", "flash_area"]


def glm_day(day: date) -> Path:
    out = WORK / f"glm_vars_{day:%Y%m%d}.npz"
    if out.exists():
        bc.log(f"GLM {day}: cached"); return out
    import netCDF4
    t0 = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    keys = bc.glm_keys_for_window(t0, t0 + timedelta(days=1))
    bc.log(f"GLM {day}: {len(keys)} files")
    cols = {k: [] for k in GLM_VARS}; kinds = {}; per_win = np.zeros(144, dtype=np.int64); skipped = 0

    def dl(key):
        return key, bc.glm_download(key)
    with cf.ThreadPoolExecutor(max_workers=8) as ex:       # downloads threaded; NetCDF parsing in this thread only
        for i, (key, raw) in enumerate(ex.map(dl, keys)):
            try:
                with netCDF4.Dataset("glm.nc", memory=raw) as d:
                    q = np.asarray(d.variables["flash_quality_flag"][:]).ravel() == 0
                    for k in GLM_VARS:
                        a, kind = low8(d.variables[k]); kinds[k] = kind
                        cols[k].append(a[q])
                w = int((bc.glm_start_time(key) - t0).total_seconds() // 600)
                if 0 <= w < 144:
                    per_win[w] += int(q.sum())
            except Exception as e:
                skipped += 1; bc.log(f"GLM {day}: skipped {key.rsplit('/', 1)[-1]} ({type(e).__name__})")
            if i % 1000 == 0:
                bc.log(f"GLM {day}: {i}/{len(keys)}")
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(tmp, per_window=per_win, kinds=json.dumps(kinds), skipped=skipped,
                        **{k: np.concatenate(v) if v else np.zeros(0, np.uint8) for k, v in cols.items()})
    tmp.rename(out)
    return out


# --------------------------------------------------------------------------------------------- Meteosat LI
LI_INT_VARS = ["radiance", "flash_footprint", "flash_duration", "latitude", "longitude", "number_of_events"]


def li_day(day: date) -> Path:
    out = WORK / f"li_vars_{day:%Y%m%d}.npz"
    if out.exists():
        bc.log(f"LI {day}: cached"); return out
    import netCDF4
    import eumetsat_li as li
    t0 = datetime(day.year, day.month, day.day)
    if datetime.utcnow() < t0 + timedelta(days=1, hours=1):
        raise SystemExit(f"LI {day}: data must be at least 1 h old (licence)")
    coll = li.store()
    prods = sorted({str(p): p for p in coll.search(dtstart=t0, dtend=t0 + timedelta(days=1))}.items())
    bc.log(f"LI {day}: {len(prods)} products")
    cols = {k: [] for k in ["t_0p1ms", "t_1ms"] + LI_INT_VARS}; kinds = {}; per_prod = []; frac_digits = []
    with tempfile.TemporaryDirectory() as raw:
        for i, (name, p) in enumerate(prods):
            z = li.fetch(p, raw)
            with zipfile.ZipFile(z) as zz:
                body = [n for n in zz.namelist() if n.endswith(".nc") and "CHK-BODY" in n]
                data = zz.read(body[0]) if body else None
            Path(z).unlink()
            if data is None:
                continue
            with netCDF4.Dataset("li.nc", memory=data) as d:
                tv = d.variables["flash_time"]; tv.set_auto_maskandscale(False)
                t = np.asarray(tv[:], dtype=np.float64).ravel()
                cols["t_0p1ms"].append((np.round(t * 1e4).astype(np.int64) & 0xFF).astype(np.uint8))
                cols["t_1ms"].append((np.round(t * 1e3).astype(np.int64) & 0xFF).astype(np.uint8))
                frac_digits.append(np.round((t % 1) * 1e6).astype(np.int64)[:2000])
                for k in LI_INT_VARS:
                    a, kind = low8(d.variables[k]); kinds[k] = kind; cols[k].append(a)
                per_prod.append(t.size)
            if i % 20 == 0:
                bc.log(f"LI {day}: {i}/{len(prods)}")
    fd = np.concatenate(frac_digits) if frac_digits else np.zeros(0, np.int64)
    res = {f"distinct_last_digit_at_1e-{k}_s": int(len(np.unique((fd // 10 ** (6 - k)) % 10))) for k in (4, 5, 6)}
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(tmp, per_product=np.array(per_prod), kinds=json.dumps(kinds), resolution=json.dumps(res),
                        **{k: np.concatenate(v) if v else np.zeros(0, np.uint8) for k, v in cols.items()})
    tmp.rename(out)
    return out


# --------------------------------------------------------------------------------------------- NIST runs
def run_90b(name: str, symbols: np.ndarray, rundir: Path) -> dict:
    if symbols.size < N_SAMPLES:
        return {"variable": name, "samples": int(symbols.size), "status": "too few samples (NIST needs 1,000,000)"}
    f = rundir / f"{name}.bin"
    symbols[:N_SAMPLES].astype(np.uint8).tofile(f)
    r = subprocess.run([str(TOOL), "-v", f.name, "8"], cwd=rundir, capture_output=True, text=True, timeout=7200)
    (rundir / f"{name}.txt").write_text(r.stdout + r.stderr)
    m = re.search(r"min\(H_original, 8 X H_bitstring\):\s*([0-9.]+)", r.stdout)
    ho = re.search(r"H_original:\s*([0-9.]+)", r.stdout); hb = re.search(r"H_bitstring:\s*([0-9.]+)", r.stdout)
    f.unlink()      # the samples are recomputable from the cached day files
    return {"variable": name, "samples": N_SAMPLES, "status": "ok" if m else f"tool error rc={r.returncode}",
            "h_min_bits_per_sample": float(m.group(1)) if m else None,
            "h_original": float(ho.group(1)) if ho else None, "h_bitstring": float(hb.group(1)) if hb else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=bc.HEADER + "\n\n" + __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    today = datetime.now(timezone.utc).date()
    ap.add_argument("--glm-days", nargs="*", default=[str(today - timedelta(days=3)), str(today - timedelta(days=2))])
    ap.add_argument("--li-days", nargs="*", default=[str(today - timedelta(days=1))])
    a = ap.parse_args()
    if not TOOL.exists():
        raise SystemExit(f"NIST tool not found at {TOOL}; run install_sibila_beacon_nist90b_v1.sh first")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rundir = WORK / "runs" / stamp; rundir.mkdir(parents=True)
    results, notes = [], {}

    g = [np.load(glm_day(date.fromisoformat(d))) for d in a.glm_days]
    if g:
        gv = {k: np.concatenate([x[k] for x in g]) for k in GLM_VARS}
        gv["goes_time_xor_energy"] = gv["flash_time_offset_of_first_event"] ^ gv["flash_energy"]
        pw = np.concatenate([x["per_window"] for x in g]); notes["goes_kinds"] = json.loads(str(g[0]["kinds"]))
        notes["goes_flashes_per_window"] = {"median": float(np.median(pw)), "p05": float(np.percentile(pw, 5)),
                                            "share_empty": float((pw == 0).mean()), "windows": int(pw.size)}
        notes["goes_skipped_files"] = int(sum(int(x["skipped"]) for x in g))
        for k, v in gv.items():
            results.append({"source": "GOES-19 GLM", **run_90b("goes_" + k, v, rundir)})
    li = [np.load(li_day(date.fromisoformat(d))) for d in a.li_days]
    if li:
        lv = {k: np.concatenate([x[k] for x in li]) for k in ["t_0p1ms", "t_1ms"] + LI_INT_VARS}
        lv["li_time_xor_radiance"] = lv["t_0p1ms"] ^ lv["radiance"]
        pp = np.concatenate([x["per_product"] for x in li])
        notes["li_kinds"] = json.loads(str(li[0]["kinds"])); notes["li_time_resolution"] = json.loads(str(li[0]["resolution"]))
        notes["li_flashes_per_window"] = {"median": float(np.median(pp)), "p05": float(np.percentile(pp, 5)),
                                          "products": int(pp.size)}
        for k, v in lv.items():
            results.append({"source": "Meteosat LI", **run_90b("li_" + k, v, rundir)})

    for r in results:
        if r.get("h_min_bits_per_sample") is not None:
            w = notes["goes_flashes_per_window"] if r["source"].startswith("GOES") else notes["li_flashes_per_window"]
            r["bits_per_window_median"] = round(r["h_min_bits_per_sample"] * w["median"], 1)
            r["bits_per_window_p05"] = round(r["h_min_bits_per_sample"] * w["p05"], 1)
    out = {"computed_utc": stamp, "glm_days": a.glm_days, "li_days": a.li_days, "tool": "NIST SP800-90B_EntropyAssessment ea_non_iid (initial estimate, 8 bits/symbol)",
           "results": results, "notes": notes}
    rep = bc.DATA / "reports"; rep.mkdir(parents=True, exist_ok=True)
    (rep / f"entropy_90b_{stamp}.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = [f"# NIST SP 800-90B non-IID min-entropy of lightning variables ({stamp})", "",
             f"Script: scripts/entropy_90b.py. Tool: {out['tool']}. GOES-19 days {', '.join(a.glm_days)} "
             f"(quality flag 0); Meteosat LI days {', '.join(a.li_days)} (all flashes). First 1,000,000 samples of each variable in time order.", "",
             "| Source | Variable (low 8 bits) | H_original | H_bitstring | Min-entropy (bits/sample) | Bits per 10-min window: median | 5th percentile |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        lines.append(f"| {r['source']} | {r['variable']} | {r.get('h_original', '')} | {r.get('h_bitstring', '')} | "
                     f"{r.get('h_min_bits_per_sample', r['status'])} | {r.get('bits_per_window_median', '')} | {r.get('bits_per_window_p05', '')} |")
    lines += ["", "Notes (evidence from the same files):", "```", json.dumps(notes, indent=1), "```", "",
              "Labels: min-entropy values are measurements by NIST's tool on these samples (evidence). Per-window figures are "
              "bits/sample x samples per window; the non-IID estimators already charge for dependence along the sequence, "
              "but dependence between variables of the same flash is not combined here (each variable stands alone). "
              "Floating-point bit patterns can reflect processing rather than nature; prefer raw integer variables."]
    md = rep / f"entropy_90b_{stamp}.md"; md.write_text("\n".join(lines) + "\n")
    bc.log(f"report {md}")


if __name__ == "__main__":
    main()
