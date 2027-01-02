#!/usr/bin/env python3
"""
Sibila® Beacon Open v1 - independent recomputation of one pulse on a second machine.

Copyright (c) 2026 Alisios Corporation. Licensed under the Apache License, Version 2.0. See LICENSE-APACHE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Python standard library only; shares no code with beacon_open.py, so that a mistake there is not repeated here.
Usage:  beacon_recheck.py FOLDER W        FOLDER holds the files of pulse W (e.g. example 20261230T1500Z)     |  --help
Checks: recipe; outside time stamps; GOES files, taken from Google's copy, against Amazon's list; input hash; link to the previous window;
slow hash; output; signature (own SLH-DSA-SHA2-128s verifier, FIPS 205). NOT checked here: Meteosat (it needs an EUMETSAT account).
Build beacon_recheck_hash first (see README). Prints one JSON line. Keeps the input hashes it has seen in chain.json.
"""
import datetime as dt, hashlib, json, os, re, shutil, subprocess, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ("SIBILA-BEACON-OPEN-V1", "SIBILA-BEACON-OPEN-V1-SHADOW")     # the public series, and the private trial of 29 December 2026
CAS = [c for c in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/opt/homebrew/etc/ca-certificates/cert.pem", "/opt/homebrew/etc/openssl@3/cert.pem", "/etc/ssl/cert.pem") if Path(c).exists()]
SSL = [o for o in ("/opt/homebrew/opt/openssl@3/bin/openssl", "/usr/local/opt/openssl@3/bin/openssl", shutil.which("openssl")) if o and Path(o).exists()]     # they differ: one may lack a root or an option
UTC = dt.timezone.utc
h3 = lambda b: hashlib.sha3_512(b).hexdigest()
enc = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
when = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def get(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r: return r.read()
        except Exception:
            if k == 3: raise
            time.sleep(5 * (k + 1))


def slh_verify(pk, msg, sig, pure):
    """SLH-DSA-SHA2-128s verification: n 16, h 63, d 7, h' 9, a 12, k 14, w 16"""
    n = 16
    if len(sig) != 7856 or len(pk) != 32: return False
    seed, root = pk[:n], pk[n:]; m = (b"\0\0" if pure else b"") + msg; R = sig[:n]; mid = hashlib.sha256(seed + bytes(48))
    def T(layer, tree, typ, a, b, c, data):
        x = mid.copy(); x.update(bytes([layer]) + tree.to_bytes(8, "big") + bytes([typ]) + b"".join(v.to_bytes(4, "big") for v in (a, b, c)) + data); return x.digest()[:n]
    q = hashlib.sha256(R + seed + root + m).digest(); d = b"".join(hashlib.sha256(R + seed + q + i.to_bytes(4, "big")).digest() for i in range(1))[:30]
    md, tree, leaf = int.from_bytes(d[:21], "big"), int.from_bytes(d[21:28], "big") & (1 << 54) - 1, int.from_bytes(d[28:30], "big") & 511; p = n; roots = b""
    for i in range(14):
        idx = md >> (12 * (13 - i)) & 4095; j = (i << 12) + idx; node = T(0, tree, 3, leaf, 0, j, sig[p:p + n]); p += n
        for z in range(1, 13): s = sig[p:p + n]; p += n; j >>= 1; node = T(0, tree, 3, leaf, z, j, s + node if idx >> (z - 1) & 1 else node + s)
        roots += node
    node = T(0, tree, 4, leaf, 0, 0, roots)
    for layer in range(7):
        g = [x for b in node for x in (b >> 4, b & 15)]; c = sum(15 - x for x in g); g += [c >> 8 & 15, c >> 4 & 15, c & 15]; ends = b""
        for i, x in enumerate(g):
            v = sig[p:p + n]; p += n
            for s in range(x, 15): v = T(layer, tree, 0, leaf, i, s, v)
            ends += v
        node = T(layer, tree, 1, leaf, 0, 0, ends); j = leaf
        for z in range(1, 10): s = sig[p:p + n]; p += n; b = j & 1; j >>= 1; node = T(layer, tree, 2, 0, z, j, s + node if b else node + s)
        leaf = tree & 511; tree >>= 9
    return node == root


def start(key):
    y, j, H, M, S = map(int, re.search(r"_s(\d{4})(\d{3})(\d\d)(\d\d)(\d\d)", key).groups()); return dt.datetime(y, 1, 1, H, M, S, tzinfo=UTC) + dt.timedelta(j - 1)


def amazon(t0, t1):
    n = "{http://s3.amazonaws.com/doc/2006-03-01/}"; out = {}; tok = ""
    while True:
        x = ET.fromstring(get("https://noaa-goes19.s3.amazonaws.com/?" + urllib.parse.urlencode({"list-type": 2, "prefix": f"GLM-L2-LCFA/{t0:%Y/%j/%H}/", **({"continuation-token": tok} if tok else {})})))
        for c in x.iter(n + "Contents"):
            k = c.find(n + "Key").text
            if t0 <= start(k) < t1: out[k] = (c.find(n + "LastModified").text, c.find(n + "ETag").text.strip('"'))
        tok = getattr(x.find(n + "NextContinuationToken"), "text", None)
        if not tok: return out


def main():
    d, w = Path(sys.argv[1]), sys.argv[2]; t_begin = time.time(); J = lambda k: json.loads((d / f"{k}_{w}.json").read_bytes()); P, I = J("pulses"), J("inputs"); N = J("notices")["body"]; b, p = I["body"], P["body"]; R = {}
    rb = (d / "recipe.json").read_bytes(); rec = json.loads(rb); t0 = dt.datetime.strptime(w, "%Y%m%dT%H%MZ").replace(tzinfo=UTC); t1 = t0 + dt.timedelta(minutes=rec["window_minutes"])
    LABEL = rec.get("label", LABELS[1]); R["label"] = LABEL in LABELS; R["recipe"] = h3(rb) == b["recipe_sha3"] == N["recipe_sha3"]; np = d / f"notices_{w}.json"; R["notice"] = h3(np.read_bytes()) == b["notice_sha3"] and when(N["window_start"]) == t0 and {b["label"], p["label"], N["label"]} == {LABEL} and b["window"] == p["window"] == w
    good = []
    for f in sorted(d.glob(f"notices_{w}.*.tsr")):
        ok = any(subprocess.run([o, "ts", "-verify", "-data", np, "-in", f, "-CAfile", c], capture_output=True).returncode == 0 for o in SSL for c in CAS); m = None
        for o in SSL: m = m or re.search(r"Time stamp: (\w+ +\d+ [\d:]+)(?:\.\d+)? (\d{4}) GMT", subprocess.run([o, "ts", "-reply", "-in", f, "-text"], capture_output=True, text=True).stdout)
        if ok and m and dt.datetime.strptime(" ".join(m.groups()), "%b %d %H:%M:%S %Y").replace(tzinfo=UTC) < t0: good.append(f.name)
    R["time_stamps"] = bool(good); A = amazon(t0, t1); limit = t1 + dt.timedelta(seconds=rec["goes"]["deadline_seconds"]); L = []
    for k in sorted(k for k in A if when(A[k][0]) <= limit):
        c = get("https://storage.googleapis.com/gcp-public-data-goes-19/" + k); L.append(f"{k.rsplit('/', 1)[-1]}|{A[k][0]}|{h3(c)}")
        if hashlib.md5(c).hexdigest() != A[k][1]: R["google_equals_amazon"] = False
    R.setdefault("google_equals_amazon", True); R["goes_files"] = L == b["goes"]; ih = h3(enc(b)); R["input_hash"] = ih == I["input_hash"] == p["input_hash"]
    C = HERE / ("chain.json" if LABEL == LABELS[1] else "chain_open_v1.json"); ch = json.loads(C.read_text()) if C.exists() else {}; pw, prev = b["previous"]; genesis = h3(rec.get("genesis", f"{LABELS[1]}|genesis|Alisios Corporation|2026-12-29").encode())
    R["link"] = prev == genesis if pw is None else (ch[pw] == prev if pw in ch else None)
    lines = (d / f"slow_{w}.txt").read_text().split(); s = rec["slow_hash"]; t = time.time(); r = subprocess.run([HERE / "beacon_recheck_hash", "verify", d / f"slow_{w}.txt", str(s["log2_steps"]), str(s["segments"]), str(min(os.cpu_count() or 1, 64))], capture_output=True, text=True).stdout.strip()
    R["slow_hash"] = r == "OK" and lines[0] == hashlib.sha256(f"{LABEL}|slow|{ih}".encode()).hexdigest() and lines[-1] == p["slow_end"]; sm = (time.time() - t) / 60; R["checkpoints"] = h3((d / f"slow_{w}.txt").read_bytes()) == p["checkpoints_sha3"]
    R["output"] = h3(f"{LABEL}|output|{ih}|{lines[-1]}".encode()) == p["output"]; g = P["signature"]; R["signature"] = bool(g) and slh_verify(next(d.glob("*.pk")).read_bytes(), enc(p), bytes.fromhex(g["value"]), g["alg"].startswith("SLH"))
    if all(v is not False for v in R.values()): ch[w] = ih; C.write_text(json.dumps(ch))
    print(json.dumps({"window": w, "ok": all(v is not False for v in R.values()), "checks": R, "goes": len(L), "valid_stamps": len(good), "slow_minutes": round(sm, 1), "total_minutes": round((time.time() - t_begin) / 60, 1)}))


if __name__ == "__main__":
    if len(sys.argv) != 3: print(__doc__); sys.exit(0)
    main()
