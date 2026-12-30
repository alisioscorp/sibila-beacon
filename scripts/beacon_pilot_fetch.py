#!/usr/bin/env python3
"""
Sibila® Beacon - pilot step 1: lightning data at full stored precision, and an inventory of archived forecasts.

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
What it fetches (days that are present are skipped):
  1. GOES-19 GLM flashes, 27 November-9 December 2026, from the public archive of NOAA, values as stored in the files
  2. GOES-19 groups and events of 2 December 2026 (numerical share of the positions)
  3. Meteosat Lightning Imager flashes, 28 November-9 December 2026 (needs an EUMETSAT account; see eumetsat_li.py)
Outputs (existing ones are never overwritten): data/pilot/*.npz, data/reports/pilot_fetch_<UTC>.md
Usage: beacon_pilot_fetch.py
"""
import argparse, concurrent.futures as cf, json, os, re, shutil, subprocess, sys, tempfile, zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beacon_common as bc  # noqa: E402

OUT = bc.DATA / "pilot"
GOES_DAYS = [date(2026, 11, 27) + timedelta(days=i) for i in range(13)]
LI_DAYS = GOES_DAYS[1:]
EVENT_DAY = date(2026, 12, 2)
FLASH = ["flash_id", "flash_time_offset_of_first_event", "flash_time_offset_of_last_event", "flash_lat", "flash_lon",
         "flash_area", "flash_energy", "flash_quality_flag"]
TREE = ["group_id", "group_parent_flash_id", "group_lat", "group_lon", "group_energy",
        "event_id", "event_parent_group_id", "event_lat", "event_lon", "event_energy", "event_time_offset"]
LI = ["flash_time", "latitude", "longitude", "radiance", "flash_footprint", "flash_duration", "number_of_events"]


def raw(v):
    v.set_auto_maskandscale(False)
    return np.asarray(v[:]).ravel()


def attrs(v):
    return {k: str(getattr(v, k)) for k in ("scale_factor", "add_offset", "_Unsigned", "units", "_FillValue") if k in v.ncattrs()}


def save(path, cols, **extra):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **{k: np.concatenate(v) for k, v in cols.items() if v}, **extra)
    tmp.rename(path)


def read_glm(data, names):
    import netCDF4
    with netCDF4.Dataset("glm.nc", memory=data) as d:
        return {k: raw(d.variables[k]) for k in names}, {k: attrs(d.variables[k]) for k in names}


def goes(day, names, stem):
    out = OUT / f"{stem}_{day:%Y%m%d}.npz"
    if out.exists():
        return "present"
    t0 = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    keys = bc.glm_keys_for_window(t0, t0 + timedelta(days=1))
    if not keys:
        return "no files in the archive"
    cols = {k: [] for k in names}; start, n = [], {p: [] for p in ("flash", "group", "event")}; meta, varying, skipped = None, set(), []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for i in range(0, len(keys), 200):                 # small batches keep few files in memory
            batch = keys[i:i + 200]
            for key, data in zip(batch, ex.map(lambda k: bc.glm_download(k), batch)):
                try:
                    c, m = read_glm(data, names)
                except Exception as e:
                    skipped.append(f"{key.rsplit('/', 1)[-1]}: {type(e).__name__}"); continue
                if meta is None: meta = m
                varying |= {k for k in names if m[k] != meta[k]}
                for k in names: cols[k].append(c[k])
                start.append(int(round((bc.glm_start_time(key) - t0).total_seconds() * 1000)))
                for p in n: n[p].append(c[f"{p}_id"].size if f"{p}_id" in c else 0)
            bc.log(f"{stem} {day}: {min(i + 200, len(keys))}/{len(keys)}")
    if meta is None:
        return f"FAILED: none of {len(keys)} files could be read"
    save(out, cols, file_start_ms=np.array(start), **{f"n_{p}": np.array(v) for p, v in n.items()},
         meta=json.dumps(meta), varying=json.dumps(sorted(varying)), skipped=json.dumps(skipped))
    return f"{len(start)} files, {sum(n['flash']) or sum(n['group'])} records, {len(skipped)} skipped, attributes varying: {sorted(varying) or 'none'}"


def meteosat(day):
    out = OUT / f"li_flash_{day:%Y%m%d}.npz"
    if out.exists():
        return "present"
    import netCDF4
    import eumetsat_li as li
    t0 = datetime(day.year, day.month, day.day)
    prods = sorted({str(p): p for p in li.store().search(dtstart=t0, dtend=t0 + timedelta(days=1))}.items())
    cols = {k: [] for k in LI}; names, n, meta, varying, skipped = [], [], None, set(), []
    with tempfile.TemporaryDirectory() as td:
        for name, p in prods:
            try:
                z = li.fetch(p, td)
                with zipfile.ZipFile(z) as zz:
                    data = zz.read([x for x in zz.namelist() if x.endswith(".nc") and "CHK-BODY" in x][0])
                Path(z).unlink()
                with netCDF4.Dataset("li.nc", memory=data) as d:
                    c = {k: raw(d.variables[k]) for k in LI}; m = {k: attrs(d.variables[k]) for k in LI}
            except Exception as e:
                skipped.append(f"{name}: {type(e).__name__}"); continue
            if meta is None: meta = m
            varying |= {k for k in LI if m[k] != meta[k]}
            for k in LI: cols[k].append(c[k])
            names.append(name); n.append(c["flash_time"].size)
    if meta is None:
        return f"FAILED: none of {len(prods)} products could be read"
    save(out, cols, product=np.array(names), n_flash=np.array(n), meta=json.dumps(meta), varying=json.dumps(sorted(varying)),
         skipped=json.dumps(skipped))
    return f"{len(n)} products, {sum(n)} flashes, {len(skipped)} skipped, attributes varying: {sorted(varying) or 'none'}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    lines, failed = [], []
    jobs = [(f"GOES flashes {d}", goes, (d, FLASH, "goes_flash")) for d in GOES_DAYS]
    jobs += [(f"GOES groups and events {EVENT_DAY}", goes, (EVENT_DAY, TREE, "goes_tree"))]
    jobs += [(f"Meteosat flashes {d}", meteosat, (d,)) for d in LI_DAYS]
    for label, fn, args in jobs:
        try:
            r = fn(*args)
        except Exception as e:
            r = f"FAILED: {type(e).__name__}: {e}"
        if r.startswith(("FAILED", "no files")): failed.append(label)
        bc.log(f"{label}: {r}"); lines.append(f"- {label}: {r}")
    status = "INCOMPLETE" if failed else "COMPLETE"
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    md = bc.DATA / "reports" / f"pilot_fetch_{stamp}.md"; md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join([f"# Sibila® Beacon pilot: data fetch {stamp}", "", f"Status: {status}",
        f"Failed: {failed or 'none'}", "", "No entropy or prediction result is computed in this step.", "", *lines]) + "\n")
    bc.log(f"{status}: {md}")
    if failed: sys.exit(1)


if __name__ == "__main__":
    main()
