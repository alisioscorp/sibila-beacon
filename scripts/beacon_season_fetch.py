#!/usr/bin/env python3
"""
Sibila® Beacon - lightning data for the seasonal runs: the pilot's 13-day window, moved by 3, 6 and 9 months.

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Reuses goes() and meteosat() of beacon_pilot_fetch.py, unchanged. The three GOES windows are fetched at once; Meteosat two at a time.
A day with files skipped is fetched a second time, and the first try is kept as *_first_try.bak. Complete days are never fetched again.
Windows fixed by the calendar before any result was seen:
  27 Aug-8 Sep, 27 May-8 Jun and 27 Feb-11 Mar 2026 (pilot: 27 Nov-9 Dec 2026). Meteosat files and values are not redistributed.
Outputs: data/season_<first day>/*.npz; report data/reports/season_fetch_<UTC>.md.
Usage:  beacon_season_fetch.py [--help]
"""
import concurrent.futures as cf, json, re, shutil, subprocess, sys, tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
if "--help" in sys.argv: print(__doc__); sys.exit()
import beacon_pilot_fetch as pf

FIRST = [date(2026, 8, 27), date(2026, 5, 27), date(2026, 2, 27)]


def part(d0, kind, out):
    pf.OUT = pf.bc.DATA / f"season_{d0:%Y%m%d}"; pf.OUT.mkdir(parents=True, exist_ok=True); D = [d0 + timedelta(days=i) for i in range(13)]; R = []
    T = [(f"GOES flashes {d}", pf.goes, (d, pf.FLASH, "goes_flash"), f"goes_flash_{d:%Y%m%d}") for d in D] + [(f"GOES groups and events {D[5]}", pf.goes, (D[5], pf.TREE, "goes_tree"), f"goes_tree_{D[5]:%Y%m%d}")] if kind == "goes" else [(f"Meteosat flashes {d}", pf.meteosat, (d,), f"li_flash_{d:%Y%m%d}") for d in D[1:]]
    for label, fn, a, stem in T:
        def run():
            try: return fn(*a)
            except Exception as e: return f"FAILED: {type(e).__name__}: {e}"
        r = run(); m = re.search(r"(\d+) skipped", r); f = pf.OUT / f"{stem}.npz"
        if m and int(m.group(1)) and f.exists():
            b = f.with_name(f"{stem}_first_try.bak"); f.rename(b); r2 = run()
            if f.exists(): r = f"{r2} (second try; first: {m.group(1)} skipped)"
            else: b.rename(f); r += f" (second try did not work: {r2})"
        pf.bc.log(f"{label}: {r}"); R.append([label, r]); Path(out).write_text(json.dumps(R))


def main():
    with tempfile.TemporaryDirectory() as td, cf.ThreadPoolExecutor(3) as g, cf.ThreadPoolExecutor(2) as m:
        def go(d, k):
            o = Path(td) / f"{d}_{k}.json"; rc = subprocess.run([sys.executable, __file__, "--part", str(d), k, str(o)], stdin=subprocess.DEVNULL).returncode
            return (json.loads(o.read_text()) if o.exists() else []) + ([[f"{k} {d}", f"FAILED: process ended with code {rc}"]] if rc else [])
        jobs = [g.submit(go, d, "goes") for d in FIRST] + [m.submit(go, d, "meteosat") for d in FIRST]; R = [x for j in jobs for x in j.result()]
    failed = sum(r.startswith(("FAILED", "no files")) for _, r in R); st = "INCOMPLETE" if failed else "COMPLETE"; t = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"; p = pf.bc.DATA / "reports" / f"season_fetch_{t}.md"
    p.write_text("\n".join([f"# Sibila® Beacon: seasonal data fetch {t}", "", f"Status: {st} (failed {failed})", "", *[f"- {a}: {r}" for a, r in R]]) + "\n")
    pf.bc.log(f"{st}: {p}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if "--part" in sys.argv: i = sys.argv.index("--part"); part(date.fromisoformat(sys.argv[i + 1]), sys.argv[i + 2], sys.argv[i + 3])
    else: main()
