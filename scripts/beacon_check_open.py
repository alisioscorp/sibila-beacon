#!/usr/bin/env python3
"""
Sibila® Beacon Open v1 - checks one pulse from its public record.

Copyright (c) 2026 Alisios Corporation. Licensed under the Apache License, Version 2.0. See LICENSE-APACHE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Needs Python 3.9 or later, nothing else. With openssl it also checks the outside time stamps; with a C compiler (cc) it can recompute the whole
slow hash. It takes nothing on trust from the beacon: the lightning files come from Google's copy of the NOAA archive, their upload times from
Amazon's.

Usage:  python3 beacon_check_open.py WINDOW [--full] [--folder DIR] [--site URL]
  WINDOW        start of the window, UTC, for example 20270110T1200Z
  --full        recomputes all 1,024 parts of the slow hash (several minutes on all cores); without it, 4 parts chosen at random
  --folder DIR  reads the record from files in DIR instead of the site
  --why         shows how each openssl program and root list of this computer judged the time stamps
  --site URL    default https://beacon.alisioscorporation.com
Prints PASS, FAIL or SKIP for each check. Exit code 0 only if nothing failed.
Meteosat files may not be redistributed: with a free EUMETSAT account the listed products can be downloaded and hashed (SHA3-512 of the BODY file).
"""
import datetime as dt, hashlib, json, os, random, re, shutil, subprocess, sys, tempfile, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

UTC = dt.timezone.utc
CAS = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/opt/homebrew/etc/ca-certificates/cert.pem", "/opt/homebrew/etc/openssl@3/cert.pem", "/usr/local/etc/openssl@3/cert.pem", "/etc/ssl/cert.pem")
SSLS = ("/opt/homebrew/opt/openssl@3/bin/openssl", "/usr/local/opt/openssl@3/bin/openssl", "/usr/bin/openssl")
h3 = lambda b: hashlib.sha3_512(b).hexdigest()
enc = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
when = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def get(url, headers={}):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "sibila-beacon-check", **headers}), timeout=90) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 or k == 3: raise
        except Exception:
            if k == 3: raise
        time.sleep(4 * (k + 1))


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


def stamp_ok(ssl, cas, data, f, why):
    """valid under any of the root lists of this computer, with any of its openssl programs (they differ: one may lack a root or an option)"""
    ok = False
    for o in ssl:
        for c in cas:
            r = subprocess.run([o, "ts", "-verify", "-data", data, "-in", f, "-CAfile", c], capture_output=True, text=True); ok |= r.returncode == 0
            e = [x.strip() for x in (r.stderr + r.stdout).splitlines() if re.search(r"error|reason|unable|expired", x, re.I)]; why.append(f"{f.name}, {o}, {c}: {'valid' if r.returncode == 0 else 'not valid: ' + (' / '.join(e)[-230:] or 'no reason given')}")
    return ok


def part(a):
    x, y, n = bytes.fromhex(a[0]), a[1], a[2]; h = hashlib.sha256
    for _ in range(n): x = h(x).digest()
    return x.hex() == y


def main():
    a = sys.argv[1:]; opt = lambda n, d=None: a[a.index(n) + 1] if n in a else d
    if not a or "--help" in a or not re.match(r"^\d{8}T\d{4}Z$", a[0]): print(__doc__); return 0 if "--help" in a else 2
    w = a[0]; full = "--full" in a; site = opt("--site", "https://beacon.alisioscorporation.com").rstrip("/"); fold = opt("--folder"); R = []
    def say(n, ok, x=""): R.append(ok); print(f"{'PASS' if ok else 'FAIL' if ok is False else 'SKIP'}  {n}{'  ' + x if x else ''}", flush=True)
    ck = {}
    names = {"pulse": f"pulses_{w}.json", "inputs": f"inputs_{w}.json", "notice": f"notices_{w}.json", "slow": f"slow_{w}.txt", "recipe": "recipe.json", "key": "key.pk", "stamp0": f"notices_{w}.0.tsr", "stamp1": f"notices_{w}.1.tsr"}
    url = {k: f"{site}/api/v1/open/{k}" + ("" if k in ("recipe", "key") else f"/{w}") for k in names}; url["stamp0"] = f"{site}/api/v1/open/stamp/{w}/0"; url["stamp1"] = f"{site}/api/v1/open/stamp/{w}/1"
    def rec(k, need=True):
        try: return (Path(fold) / names[k]).read_bytes() if fold else get(url[k], ck)
        except Exception as e:
            if need: raise SystemExit(f"STOP: {k} of {w} not available ({type(e).__name__}: {e}). The archive shows whether this window has a pulse.")
    praw, iraw, nraw, sraw, rraw, pk = (rec(k) for k in ("pulse", "inputs", "notice", "slow", "recipe", "key")); P, I, N = json.loads(praw), json.loads(iraw), json.loads(nraw)["body"]; b, p, cfg = I["body"], P["body"], json.loads(rraw); lab = b["label"]
    t0 = dt.datetime.strptime(w, "%Y%m%dT%H%MZ").replace(tzinfo=UTC); t1 = t0 + dt.timedelta(minutes=cfg["window_minutes"])
    say("rules and notice are those named in the record", h3(rraw) == b["recipe_sha3"] == N["recipe_sha3"] and h3(nraw) == b["notice_sha3"] and when(N["window_start"]) == t0 and b["window"] == p["window"] == w and {lab, p["label"], N["label"]} == {lab})
    ssl = list(dict.fromkeys(x for x in (*SSLS, shutil.which("openssl")) if x and Path(x).exists())); cas = [c for c in dict.fromkeys((os.environ.get("SSL_CERT_FILE"), *CAS)) if c and Path(c).exists()]; good, why = [], []
    if ssl and cas:
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "n"; q.write_bytes(nraw)
            for k in ("stamp0", "stamp1"):
                r = rec(k, False)
                if not r: why.append(f"{k}: no file"); continue
                f = Path(d) / k; f.write_bytes(r); ok = stamp_ok(ssl, cas, q, f, why); m = None
                for o in ssl: m = m or re.search(r"Time stamp: (\w+ +\d+ [\d:]+)(?:\.\d+)? (\d{4}) GMT", subprocess.run([o, "ts", "-reply", "-in", f, "-text"], capture_output=True, text=True).stdout)
                if ok and m and dt.datetime.strptime(" ".join(m.groups()), "%b %d %H:%M:%S %Y").replace(tzinfo=UTC) < t0: good.append(" ".join(m.groups()))
                elif ok: why.append(f"{k}: valid, but its time could not be read or is not before the window")
        say("notice time-stamped by an outside authority before the window", bool(good), ", ".join(good) + (" UTC" if good else ""))
        if "--why" in a or not good: print("".join(f"      {x}\n" for x in why), end="")
    else: say("outside time stamps", None, "openssl or its root certificates not found")
    A = amazon(t0, t1); lim = t1 + dt.timedelta(seconds=cfg["goes"]["deadline_seconds"]); L = []; same = True
    for k in sorted(k for k in A if when(A[k][0]) <= lim):
        c = get("https://storage.googleapis.com/gcp-public-data-goes-19/" + k); L.append(f"{k.rsplit('/', 1)[-1]}|{A[k][0]}|{h3(c)}"); same &= hashlib.md5(c).hexdigest() == A[k][1]
    say("lightning files of GOES-19: names, upload times and contents", L == b["goes"] and same, f"{len(L)} files")
    say("lightning products of Meteosat", None, f"{len(b['meteosat'])} listed; they need an EUMETSAT account")
    ih = h3(enc(b)); say("hash of all inputs", ih == I["input_hash"] == p["input_hash"]); pw, prev = b["previous"]
    if pw is None: say("first window of the chain, linked to the text in the rules", h3(cfg["genesis"].encode()) == prev if "genesis" in cfg else None)
    elif fold: say("link to the previous window", None, "not checked with --folder")
    else: say("link to the previous window", h3(enc(json.loads(get(f"{site}/api/v1/open/inputs/{pw}", ck))["body"])) == prev, pw)
    s = cfg["slow_hash"]; n = s["segments"]; step = (1 << s["log2_steps"]) // n; lines = sraw.decode().split()
    ends = len(lines) == n + 1 and lines[0] == hashlib.sha256(f"{lab}|slow|{ih}".encode()).hexdigest() and lines[-1] == p["slow_end"] and h3(sraw) == p["checkpoints_sha3"]
    say("start, end and checkpoints of the slow hash", ends); t = time.time(); cores = os.cpu_count() or 1
    if ends and full:
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc: say("slow hash, all parts", None, "no C compiler found")
        else:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d); own = Path(__file__).resolve().parent / "beacon_recheck_hash.c"; src = own.read_bytes() if own.exists() else get(f"{site}/api/v1/code/beacon_recheck_hash.c", ck); (d / "c.c").write_bytes(src); (d / "s").write_bytes(sraw)
                subprocess.run([cc, "-O3", "-w", "-pthread", d / "c.c", "-o", d / "c"], check=True); r = subprocess.run([d / "c", "verify", d / "s", str(s["log2_steps"]), str(n), str(min(cores, 64))], capture_output=True, text=True).stdout.strip()
            say(f"slow hash, all {n} parts", r == "OK", f"{(time.time() - t) / 60:.1f} min")
    elif ends:
        ks = random.SystemRandom().sample(range(n), 4)
        with ProcessPoolExecutor(min(4, cores)) as ex: ok = all(ex.map(part, [(lines[k], lines[k + 1], step) for k in ks]))
        say(f"slow hash, 4 of {n} parts at random", ok, f"{time.time() - t:.0f} s; a sample only, --full recomputes them all")
    say("output", h3(f"{lab}|output|{ih}|{lines[-1]}".encode()) == p["output"], p["output"][:32] + "..."); g = P["signature"]
    say("signature SLH-DSA-SHA2-128s", bool(g) and slh_verify(pk, enc(p), bytes.fromhex(g["value"]), g["alg"].startswith("SLH")))
    bad = sum(x is False for x in R); print(f"\n{'FAILED: ' + str(bad) if bad else 'NOTHING FAILED'} ({sum(x is True for x in R)} passed, {sum(x is None for x in R)} skipped)"); return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
