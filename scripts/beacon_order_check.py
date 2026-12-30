#!/usr/bin/env python3
"""
Sibila® Beacon - publication times of the inputs, which set the deadlines and the length of the slow hash.

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Output: data/reports/order_check_<UTC>.md (never overwritten).

  1 GOES publication: for every GLM file of the last N days, the upload time stamped by Amazon less the end time in the file
    name. Sets the deadline after which a file counts as missing.
  2 The same files on Google Cloud: how many are there, how many are byte-identical (MD5), and their time stamps.
  3 Meteosat: which time stamps the EUMETSAT Data Store gives for each product, and the ingestion delay.
  4 Lightning in short intervals: fewest GOES flashes in 1 and 2 minutes, from the pilot data of 27 Nov-9 Dec 2026.
  5 Slow hash: time per step of SHA-256 and SHA3-512 in sequence on one core, with OpenSSL.
Usage: beacon_order_check.py [--days 7]
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SIBILA_BEACON_DATA", REPO / "data"))
UTC = timezone.utc
C = r"""
#include <openssl/evp.h>
#include <stdio.h>
#include <time.h>
int main(void){unsigned char b[64]={1};unsigned l;struct timespec a,c;EVP_MD_CTX*x=EVP_MD_CTX_new();const EVP_MD*m[2]={EVP_sha256(),EVP_sha3_512()};int z[2]={32,64};
for(int k=0;k<2;k++)for(int r=0;r<3;r++){long n=5000000;clock_gettime(CLOCK_MONOTONIC,&a);for(long i=0;i<n;i++){EVP_DigestInit_ex(x,m[k],0);EVP_DigestUpdate(x,b,z[k]);EVP_DigestFinal_ex(x,b,&l);}
clock_gettime(CLOCK_MONOTONIC,&c);printf("%s %.1f\n",k?"SHA3-512":"SHA-256",((c.tv_sec-a.tv_sec)*1e9+c.tv_nsec-a.tv_nsec)/n);}return b[0]==0&&b[1]==0&&b[2]==0;}
"""


def get(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r: return r.read()
        except Exception:
            if k == 3: raise


def s3(prefix):
    out, tok = {}, None
    while True:
        q = {"list-type": "2", "prefix": prefix, **({"continuation-token": tok} if tok else {})}
        x = ET.fromstring(get("https://noaa-goes19.s3.amazonaws.com/?" + urllib.parse.urlencode(q))); ns = x.tag.split("}")[0] + "}"
        for c in x.iter(ns + "Contents"):
            out[c.find(ns + "Key").text] = (datetime.fromisoformat(c.find(ns + "LastModified").text.replace("Z", "+00:00")), c.find(ns + "ETag").text.strip('"'))
        tok = getattr(x.find(ns + "NextContinuationToken"), "text", None)
        if not tok: return out


def gcs(prefix):
    import base64
    out, tok = {}, None
    while True:
        q = {"prefix": prefix, "fields": "nextPageToken,items(name,updated,md5Hash)", **({"pageToken": tok} if tok else {})}
        x = json.loads(get("https://storage.googleapis.com/storage/v1/b/gcp-public-data-goes-19/o?" + urllib.parse.urlencode(q)))
        for i in x.get("items", []): out[i["name"]] = (datetime.fromisoformat(i["updated"].replace("Z", "+00:00")), base64.b64decode(i.get("md5Hash", "")).hex())
        tok = x.get("nextPageToken")
        if not tok: return out


def end_time(key):
    m = re.search(r"_e(\d{4})(\d{3})(\d\d)(\d\d)(\d\d)(\d)", key); y, j, h, mi, s, t = map(int, m.groups())
    return datetime(y, 1, 1, tzinfo=UTC) + timedelta(days=j - 1, hours=h, minutes=mi, seconds=s + t / 10)


def dist(v): return "none" if not len(v) else "median {:.1f}, 99% {:.1f}, 99.9% {:.1f}, maximum {:.1f}".format(*np.percentile(v, [50, 99, 99.9]), max(v)) + f" (n = {len(v):,})"


def goes(days):
    now = datetime.now(UTC); D, late, gd, same, miss, n = [], [], [], 0, 0, 0; L = []; gfail = None
    for k in range(days, 0, -1):
        d = now - timedelta(days=k); p = f"GLM-L2-LCFA/{d:%Y}/{d:%j}/"; a = s3(p); D += [(t - end_time(key)).total_seconds() for key, (t, _) in a.items()]
        late += [f"{key.rsplit('/', 1)[-1]}: {(t - end_time(key)).total_seconds():.0f} s" for key, (t, _) in a.items() if (t - end_time(key)).total_seconds() > 120]; n += len(a)
        try:
            g = gcs(p); c = a.keys() & g.keys(); miss += len(a.keys() - g.keys()); same += sum(a[x][1] == g[x][1] for x in c); gd += [(g[x][0] - end_time(x)).total_seconds() for x in c]
        except Exception as e: gfail = f"{type(e).__name__}: {e}"
        print(f"GOES {d:%Y-%m-%d}: {len(a)} files", flush=True)
    L += [f"- Files on Amazon: {n:,} in {days} days ({days * 4320:,} expected).", f"- Amazon upload time less end of the file (s): {dist(D)}.", f"- Later than 60 s: {sum(x > 60 for x in D)}; than 120 s: {sum(x > 120 for x in D)}; than 300 s: {sum(x > 300 for x in D)}.", *[f"  - {x}" for x in late[:15]]]
    return L, ([f"- FAILED: {gfail}"] if gfail else []) + [f"- In both stores: {len(gd):,}; missing on Google: {miss:,}; identical MD5: {same:,}.", f"- Google time stamp less end of the file (s): {dist(gd)}."]


def meteosat(days):
    import eumetsat_li as li
    end = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=2); P = {str(p): p for p in li.store().search(dtstart=end - timedelta(days=days), dtend=end)}
    names = ("sensing_start", "sensing_end", "ingested", "processingTime", "md5", "size", "timeliness"); first = next(iter(P.values()), None); L = [f"- Products: {len(P):,} in {days} days ({days * 144:,} expected)."]
    if first is None: return L
    for k in names:
        try: L.append(f"- Field `{k}`: {getattr(first, k)}")
        except Exception as e: L.append(f"- Field `{k}`: not available ({type(e).__name__})")
    v, bad = [], 0
    for p in P.values():
        try:
            f = lambda t: (t if isinstance(t, datetime) else datetime.fromisoformat(str(t).replace("Z", "+00:00"))).replace(tzinfo=None); v.append((f(p.ingested) - f(p.sensing_end)).total_seconds() / 60)
        except Exception: bad += 1
    return L + [f"- Ingestion less end of sensing (min): {dist(v)}; unreadable: {bad}.", f"- Later than 9 min: {sum(x > 9 for x in v)}; than 15 min: {sum(x > 15 for x in v)}."]


def short():
    m = {1: [], 2: []}
    for f in sorted((DATA / "pilot").glob("goes_flash_*.npz")):
        z = np.load(f); w = z["file_start_ms"] // 60000; c = np.bincount(w, z["n_flash"], 1440); k = np.bincount(w, minlength=1440); ok = k == 3
        m[1] += c[ok].tolist(); m[2] += (c[:-1] + c[1:])[ok[:-1] & ok[1:]].tolist()
    return [f"- {k} min: fewest {min(v):,.0f} flashes, 1% {np.percentile(v, 1):,.0f}, median {np.median(v):,.0f} (n = {len(v):,}; all quality flags)." for k, v in m.items() if v] or ["- no pilot files"]


def slow():
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "h.c").write_text(C); o = "/opt/homebrew/opt/openssl@3"; inc = [f"-I{o}/include", f"-L{o}/lib", f"-Wl,-rpath,{o}/lib"] if Path(o).exists() else []
        r = subprocess.run(["cc", "-O2", f"{t}/h.c", "-o", f"{t}/h", *inc, "-lcrypto"], capture_output=True, text=True)
        if r.returncode: return [f"- FAILED to compile: {r.stderr[-300:]}"]
        x = [l.split() for l in subprocess.run([f"{t}/h"], capture_output=True, text=True).stdout.splitlines()]
    out = []
    for n in ("SHA-256", "SHA3-512"):
        b = min(float(v) for k, v in x if k == n); out.append(f"- {n}: {b:.0f} ns per step (best of 3, at the job's priority); {3600e9 / b:.2e} steps per hour, about 2^{np.log2(3600e9 / b):.1f}.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--days", type=int, default=7); n = ap.parse_args().days; fail = []
    def part(f, *a):
        try: return f(*a)
        except Exception as e: fail.append(f.__name__); return [f"- FAILED: {type(e).__name__}: {e}"]
    g = part(goes, n); g = g if isinstance(g, tuple) else (g, ["- not run"]); S = [("1. GOES files on Amazon", g[0]), ("2. The same files on Google Cloud", g[1])]
    for t, f, a in (("3. Meteosat products", meteosat, (n,)), ("4. Lightning in short intervals", short, ()), ("5. Slow hash", slow, ())): S.append((t, part(f, *a))); print(t, "done", flush=True)
    if any("FAILED" in x for _, L in S for x in L) and not fail: fail.append("one part")
    st = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}"; M = [f"# Sibila® Beacon: publication times of the inputs {st}", "", "Status: " + ("INCOMPLETE (" + ", ".join(fail) + ")" if fail else "COMPLETE")]
    for t, L in S: M += ["", f"## {t}", "", *L]
    R = DATA / "reports"; R.mkdir(parents=True, exist_ok=True); p = R / f"order_check_{st}.md"; p.write_text("\n".join(M) + "\n")
    print("DONE:", p)


if __name__ == "__main__": main()
