#!/usr/bin/env python3
"""
Sibila® Beacon Open v1 - Meteosat lightning flash products of one window, with the time EUMETSAT ingested them.

Copyright (c) 2026 Alisios Corporation. Licensed under the Apache License, Version 2.0. See LICENSE-APACHE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Uses eumetsat_li.py. Keeps no data file. Prints one JSON line {"rows": [{product, start, end, ingested, body, sha3}]} or {"error": "..."}.
Usage:  beacon_open_li.py 2026-12-30T12:00:00Z 2026-12-30T13:00:00Z [--list]      --list: no download, no hashes
"""
import datetime as dt, hashlib, json, sys, tempfile, zipfile
if "--help" in sys.argv: print(__doc__); sys.exit()


def main():
    import eumetsat_li as li
    t0, t1 = (dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ") for s in sys.argv[1:3]); P = {}
    for p in li.store().search(dtstart=t0, dtend=t1):
        if t0 <= p.sensing_start.replace(tzinfo=None) < t1: P[str(p)] = p
    f = lambda t: (t if isinstance(t, dt.datetime) else dt.datetime.fromisoformat(str(t).replace("Z", "+00:00"))).replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%S.%fZ"); rows = []
    with tempfile.TemporaryDirectory() as raw:
        for n in sorted(P, key=lambda n: (P[n].sensing_start, n)):
            p = P[n]; r = dict(product=n, start=f(p.sensing_start), end=f(p.sensing_end), ingested=f(p.ingested))
            if "--list" not in sys.argv:
                with zipfile.ZipFile(li.fetch(p, raw)) as z:
                    b = [x for x in z.namelist() if x.endswith(".nc") and "CHK-BODY" in x]
                    if len(b) != 1: raise RuntimeError(f"{n}: {len(b)} body files")
                    r.update(body=b[0].rsplit("/", 1)[-1], sha3=hashlib.sha3_512(z.read(b[0])).hexdigest())
            rows.append(r)
    print(json.dumps({"rows": rows}))


try: main()
except Exception as e: print(json.dumps({"error": f"{type(e).__name__}: {str(e)[:200]}"})); sys.exit(1)
