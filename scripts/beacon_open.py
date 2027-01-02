#!/usr/bin/env python3
"""
Sibila® Beacon Open v1 - makes the hourly notices and pulses, and recomputes them.

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
  --notice     (hourly, minute 50) notice for the window that opens in 60-120 min: one weather report (METAR) per country, a Bitcoin
               block with 6 confirmations, signed, and time-stamped by outside authorities (RFC 3161)
  --pulse      (hourly, minute 6) lists the GOES files of the window just ended; collects the inputs of every window that is due
               (Meteosat only when 1 h old, when access is free for any use); runs the slow hash; writes the signed pulse
  --report     summary of the pulses made so far
  --verify W   recomputes pulse W (e.g. 20261230T1200Z): time stamps, GOES files from Google's copy, Meteosat, slow hash, output
  --preflight  checks every outside service and tool once, writes nothing
A window has no pulse (a signed "void" record stays for ever) if no time stamp is valid and earlier than the window, if the last Meteosat
product is missing or late, or if fewer than 15 of the last 30 GOES files are there. A failed download is only a delay: it is tried again.
Data: data/open/{notices,early,inputs,slow,pulses,void}/, never overwritten. To check a published pulse use beacon_check_open.py instead.
The signing key is made at the first run in the folder named in BEACON_KEYS (default ~/.beacon_keys) and must never be published.
The label and the first value of the chain are in recipe.json. A beacon run by somebody else needs its own.
Needs: liboqs with its Python package, OpenSSL 3, eumdac with an EUMETSAT account, and scripts/beacon_slowhash (see README).
"""
from __future__ import annotations
import argparse, fcntl, gzip, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time, urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
import beacon_common as bc

HERE = Path(__file__).resolve().parent
RECIPE = bc.REPO / "recipe.json"
ROOT = bc.DATA / "open"
SLOW = HERE / "beacon_slowhash"
LI = HERE / "beacon_open_li.py"
KEYS = Path(os.environ.get("BEACON_KEYS", Path.home() / ".beacon_keys"))
DOMAIN, GENESIS = (lambda r: (r["label"], bc.sha3(r["genesis"].encode())))(json.loads(RECIPE.read_bytes()))      # label and first value of the chain are in the published rules
STATIONS = "https://aviationweather.gov/data/cache/stations.cache.json.gz"
OPENSSL = next((p for p in ("/opt/homebrew/opt/openssl@3/bin/openssl", shutil.which("openssl") or "") if p and Path(p).exists()), "openssl")
ROOTS = [p for p in ("/opt/homebrew/etc/ca-certificates/cert.pem", "/opt/homebrew/etc/openssl@3/cert.pem", "/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt") if Path(p).exists()]
now = lambda: datetime.now(timezone.utc)
canon = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
wid = lambda t: t.strftime("%Y%m%dT%H%MZ")
unwid = lambda s: datetime.strptime(s, "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
fp = lambda kind, w, ext="json": ROOT / kind / f"{kind}_{w}.{ext}"
load = lambda p: json.loads(p.read_text())
stamp = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))


def recipe(): raw = RECIPE.read_bytes(); return json.loads(raw), bc.sha3(raw)


# ------------------------------------------------------------------------------------------------ signature
def signer():
    os.environ.setdefault("OQS_INSTALL_PATH", "/opt/homebrew/opt/liboqs")
    import oqs
    alg = next((a for a in ("SLH_DSA_PURE_SHA2_128S", "SLH-DSA-SHA2-128s", "SPHINCS+-SHA2-128s-simple") if a in oqs.get_enabled_sig_mechanisms()), None)
    if not alg: raise RuntimeError("no SLH-DSA in liboqs")
    sk, pk = KEYS / f"beacon_{alg}.sk", ROOT / f"beacon_{alg}.pk"
    if not sk.exists():
        s = oqs.Signature(alg); k = s.generate_keypair(); KEYS.mkdir(parents=True, exist_ok=True); fd = os.open(sk, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f: f.write(s.export_secret_key())
        ROOT.mkdir(parents=True, exist_ok=True); pk.write_bytes(k); bc.log(f"new {alg} key")
    return alg, oqs.Signature(alg, sk.read_bytes())


def write_signed(path, body):
    try: alg, s = signer(); sig = {"alg": alg, "value": s.sign(canon(body)).hex()}
    except Exception as e: bc.log(f"signature FAILED: {type(e).__name__}: {e}"); sig = None
    bc.write_new(path, canon({"body": body, "signature": sig}))


# ------------------------------------------------------------------------------------------------ time stamps (RFC 3161)
def ossl(*a): return subprocess.run([OPENSSL, *map(str, a)], capture_output=True, text=True, timeout=60)


def tsa_post(url, query):
    import urllib.request
    r = urllib.request.Request(url, data=query, headers={"Content-Type": "application/timestamp-query", "User-Agent": bc.USER_AGENT})
    with urllib.request.urlopen(r, timeout=30) as f: return f.read()


def tsa_check(data, tsr):
    """time in a reply, and whether it is valid for this file under a known root certificate"""
    t = ossl("ts", "-reply", "-in", tsr, "-text").stdout; m = re.search(r"Time stamp: (\w{3}) +(\d+) (\d\d:\d\d:\d\d)(?:\.\d+)? (\d{4}) GMT", t)
    when = datetime.strptime(f"{m[1]} {m[2]} {m[3]} {m[4]}", "%b %d %H:%M:%S %Y").replace(tzinfo=timezone.utc) if m else None
    return when, any(ossl("ts", "-verify", "-data", data, "-in", tsr, "-CAfile", c).returncode == 0 for c in ROOTS)


def time_stamp(path, urls):
    out = []
    for i, u in enumerate(urls):
        tsr = path.with_suffix(f".{i}.tsr")
        try:
            with tempfile.TemporaryDirectory() as d:
                q = Path(d) / "q"; r = ossl("ts", "-query", "-data", path, "-sha512", "-cert", "-out", q)
                if r.returncode: raise RuntimeError(r.stderr[-200:])
                bc.write_new(tsr, tsa_post(u, q.read_bytes()))
            when, ok = tsa_check(path, tsr); out.append((u, when, ok))
        except Exception as e: out.append((u, None, False)); bc.log(f"time stamp {u}: {type(e).__name__}: {e}")
    return out


def stamps_before(path, t):
    """authorities with a valid stamp on this notice, earlier than t"""
    return [str(when) for when, ok in (tsa_check(path, p) for p in sorted(path.parent.glob(path.stem + ".*.tsr"))) if ok and when and when < t]


# ------------------------------------------------------------------------------------------------ notice
def countries():
    j = json.loads(gzip.decompress(bc.http_get(STATIONS, timeout=120))); return {str(s.get("icaoId") or s.get("id") or ""): s.get("country") for s in j if s.get("country")}


def pick_stations(rows, cc, w, max_h, t):
    best = {}
    for r in rows:
        s = (r.get("station_id") or "").strip(); c = cc.get(s)
        try: age = (t - stamp(r["observation_time"])).total_seconds() / 3600; float(r["temp_c"])
        except (KeyError, ValueError, TypeError): continue
        if c and 0 <= age <= max_h: k = bc.sha3(f"{w}|{s}".encode()); best[c] = min(best.get(c, (k, r)), (k, r), key=lambda x: x[0])
    return [f"{c}|{best[c][1]['station_id']}|{best[c][1]['observation_time']}|{best[c][1]['raw_text']}" for c in sorted(best)]


def notice():
    rec, rsha = recipe(); n = now(); t0 = (n + timedelta(minutes=rec["notice_lead_minutes"], seconds=3599)).replace(minute=0, second=0, microsecond=0); w = wid(t0); path = fp("notices", w)
    if path.exists(): return bc.log(f"notice {w} exists")
    try: st = pick_stations(bc.metar_rows(bc.metar_snapshot()), countries(), w, rec["stations"]["max_report_age_hours"], n)
    except Exception as e: st = []; bc.log(f"stations FAILED: {type(e).__name__}: {e}")             # no randomness is credited to them
    h = bc.btc_tip_height() - rec["bitcoin_confirmations"] + 1; bh, apis = bc.btc_block_hash(h)
    write_signed(path, {"label": DOMAIN, "version": "Open", "window_start": bc.iso(t0), "window_end": bc.iso(t0 + timedelta(minutes=rec["window_minutes"])), "recipe_sha3": rsha, "bitcoin": {"height": h, "hash": bh}, "stations": st, "made_at": bc.iso(n)})
    s = time_stamp(path, rec["timestamp_authorities"]); bc.log(f"notice {w}: {len(st)} countries, block {h}, valid time stamps {sum(x[2] for x in s)} of {len(s)}")


# ------------------------------------------------------------------------------------------------ inputs
def goes_list(t0, t1):
    out, h = [], t0; ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    while h < t1:
        tok = None
        while True:
            q = {"list-type": "2", "prefix": f"{bc.GLM_PREFIX}/{h:%Y/%j/%H}/", **({"continuation-token": tok} if tok else {})}; x = ET.fromstring(bc.http_get(f"https://{bc.GLM_BUCKET}.s3.amazonaws.com/?" + urllib.parse.urlencode(q)))
            for c in x.iter(ns + "Contents"):
                k = c.find(ns + "Key").text; s = bc.glm_start_time(k)
                if s and t0 <= s < t1: out.append({"key": k, "stamp": c.find(ns + "LastModified").text, "md5": c.find(ns + "ETag").text.strip('"')})
            tok = getattr(x.find(ns + "NextContinuationToken"), "text", None)
            if not tok: break
        h += timedelta(hours=1)
    return sorted(out, key=lambda r: r["key"])


def li_rows(t0, t1, *opt):
    r = subprocess.run([sys.executable, str(LI), bc.iso(t0), bc.iso(t1), *opt], capture_output=True, text=True, timeout=1200); L = [x for x in r.stdout.splitlines() if x.startswith("{")]; j = json.loads(L[-1]) if L else {"error": r.stderr[-200:]}
    if "error" in j: raise RuntimeError(f"Meteosat: {j['error']}")
    return j["rows"]


def previous(w):
    p = [x for x in sorted((ROOT / "inputs").glob("inputs_*.json")) if x.stem[7:] < w]; return (p[-1].stem[7:], load(p[-1])["input_hash"]) if p else (None, GENESIS)


def select(rec, t1, G, L):
    """files on time, late ones, and the reason for having no pulse (or None)"""
    dg, dl = (t1 + timedelta(seconds=rec[k]["deadline_seconds"]) for k in ("goes", "meteosat")); og, ol = [g for g in G if stamp(g["stamp"]) <= dg], [r for r in L if stamp(r["ingested"]) <= dl]
    last = sum(bc.glm_start_time(g["key"]) >= t1 - timedelta(minutes=10) for g in og); why = None
    if last < rec["goes"]["last_files_needed"]: why = f"only {last} of the last {rec['goes']['last_files']} GOES files on time"
    elif not any(stamp(r["start"]) >= t1 - timedelta(minutes=10) for r in ol): why = "last Meteosat product missing or late"
    return og, ol, [g["key"].rsplit("/", 1)[-1] for g in G if g not in og] + [r["product"] for r in L if r not in ol], why


def input_body(w, nsha, rsha, og, ol, prev):
    return {"label": DOMAIN, "window": w, "notice_sha3": nsha, "recipe_sha3": rsha, "goes": [f"{g['key'].rsplit('/', 1)[-1]}|{g['stamp']}|{g['sha3']}" for g in og], "meteosat": [f"{r['body']}|{r['ingested']}|{r['sha3']}" for r in ol], "previous": list(prev)}


def fetch_goes(og, google=False):
    for g in og:
        u = f"https://storage.googleapis.com/gcp-public-data-goes-19/{g['key']}" if google else f"https://{bc.GLM_BUCKET}.s3.amazonaws.com/{g['key']}"; b = bc.http_get(u, timeout=120)
        if hashlib.md5(b).hexdigest() != g["md5"]: raise RuntimeError(f"{g['key']}: content does not match its MD5")
        g["sha3"] = bc.sha3(b)


def collect(w):
    """True when the window is settled (inputs or void written)"""
    np = fp("notices", w); body = load(np)["body"]; rec, rsha = recipe(); t0, t1 = bc.parse_iso(body["window_start"]), bc.parse_iso(body["window_end"])
    if body["recipe_sha3"] != rsha: void(w, "recipe changed after the notice"); return True
    ts = stamps_before(np, t0)
    if not ts: void(w, "no valid outside time stamp before the window"); return True
    G, L = goes_list(t0, t1), li_rows(t0, t1); og, ol, late, why = select(rec, t1, G, L)
    if why: void(w, why, {"goes_files": len(G), "meteosat_products": len(L), "late": late}); return True
    fetch_goes(og); prev = previous(w); b = input_body(w, bc.sha3_file(np), rsha, og, ol, prev); ih = bc.sha3(canon(b))
    bc.write_new(fp("inputs", w), canon({"body": b, "input_hash": ih, "late": late, "goes_missing": rec["goes"]["files_expected"] - len(G), "time_stamps": ts, "goes_raw": [{k: g[k] for k in ("key", "stamp", "md5")} for g in G], "collected_at": bc.iso(now())}))
    bc.log(f"inputs {w}: {len(og)} GOES, {len(ol)} Meteosat, late {len(late)}"); return True


def void(w, why, more=None): write_signed(fp("void", w), {"label": DOMAIN, "window": w, "reason": why, **(more or {}), "recorded_at": bc.iso(now())}); bc.log(f"VOID {w}: {why}")


# ------------------------------------------------------------------------------------------------ slow hash and pulse
def slow_start(ih): return hashlib.sha256(f"{DOMAIN}|slow|{ih}".encode()).hexdigest()
def output(ih, end): return bc.sha3(f"{DOMAIN}|output|{ih}|{end}".encode())


def finish(w, rec, secs):
    I = load(fp("inputs", w)); L = fp("slow", w, "txt").read_text().split(); t1 = unwid(w) + timedelta(minutes=rec["window_minutes"])
    if len(L) != rec["slow_hash"]["segments"] + 1 or L[0] != slow_start(I["input_hash"]): raise RuntimeError(f"slow hash of {w} is incomplete")
    n = now(); write_signed(fp("pulses", w), {"label": DOMAIN, "version": "Open", "window": w, "input_hash": I["input_hash"], "slow_end": L[-1], "checkpoints_sha3": bc.sha3_file(fp("slow", w, "txt")), "output": output(I["input_hash"], L[-1]), "late": I["late"], "goes_missing": I["goes_missing"],
        "slow_seconds": round(secs), "minutes_after_window": round((n - t1).total_seconds() / 60, 1), "produced_at": bc.iso(n)}); bc.log(f"PULSE {w}: slow hash {secs / 60:.1f} min, {(n - t1).total_seconds() / 60:.0f} min after the window")


def pulse():
    ROOT.mkdir(parents=True, exist_ok=True); lock = open(ROOT / "pulse.lock", "w")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: return bc.log("previous run still working; its windows follow next hour")
    rec, _ = recipe(); W = timedelta(minutes=rec["window_minutes"]); stuck = False; names = lambda k: {p.stem[len(k) + 1:] for p in (ROOT / k).glob(f"{k}_*.json")}; todo = sorted(names("notices") - names("inputs") - names("void"))
    for w in todo:                                                                      # list the files soon after the window, to see later changes
        t1 = unwid(w) + W; age = (now() - t1).total_seconds()
        if 240 <= age < 3000 and not fp("early", w).exists():
            try: bc.write_new(fp("early", w), canon({"listed_at": bc.iso(now()), "goes": goes_list(t1 - W, t1)}))
            except Exception as e: bc.log(f"early list {w}: {type(e).__name__}: {e}")
    for w in todo:
        if (now() - unwid(w) - W).total_seconds() < max(rec["meteosat"]["deadline_seconds"], rec["meteosat"]["wait_seconds"]): break
        try: collect(w)
        except Exception as e: bc.log(f"{w} waits, tried again next hour: {type(e).__name__}: {e}"); stuck = (now() - unwid(w) - W).total_seconds() > 5 * 3600; break   # keep the order of the chain
    run = []; s = rec["slow_hash"]; most = 3
    for w in sorted(names("inputs") - names("pulses"))[:most]:
        p = fp("slow", w, "txt")
        if not p.exists(): bc.write_new(p, (slow_start(load(fp("inputs", w))["input_hash"]) + "\n").encode())
        run.append((w, time.time(), subprocess.Popen([str(SLOW), "run", str(p), str(s["log2_steps"]), str(s["segments"])], stdout=subprocess.DEVNULL)))
    bad = 0
    for w, t, h in run:
        h.wait()
        try: finish(w, rec, time.time() - t)
        except Exception as e: bad += 1; bc.log(f"{w}: {type(e).__name__}: {e}")
    if stuck: bc.log("a window has waited more than 5 hours for its inputs: look at the messages above")
    if bad or stuck: sys.exit(1)


# ------------------------------------------------------------------------------------------------ verification, report, preflight
def verify(w, threads):
    rec, rsha = recipe(); P, I, np = load(fp("pulses", w)), load(fp("inputs", w)), fp("notices", w); b = I["body"]; t0 = unwid(w); t1 = t0 + timedelta(minutes=rec["window_minutes"]); R = []; say = lambda n, ok, x="": (R.append(ok), print(f"{'PASS' if ok else 'FAIL' if ok is False else 'SKIP'}  {n} {x}", flush=True))
    ts = stamps_before(np, t0); say("notice time-stamped before the window", bool(ts), ", ".join(ts)); say("notice and recipe hashes", bc.sha3_file(np) == b["notice_sha3"] and rsha == b["recipe_sha3"]); G = goes_list(t0, t1)
    try: L = li_rows(t0, t1); note = ""
    except Exception as e: L = None; note = str(e)[:120]
    now_g = {(g["key"], g["stamp"], g["md5"]) for g in G}; say("GOES upload stamps on Amazon unchanged", now_g == {(g["key"], g["stamp"], g["md5"]) for g in I["goes_raw"]})
    og = [g for g in I["goes_raw"] if stamp(g["stamp"]) <= t1 + timedelta(seconds=rec["goes"]["deadline_seconds"])]; fetch_goes(og, True); say("GOES files from Google's copy", [f"{g['key'].rsplit('/', 1)[-1]}|{g['stamp']}|{g['sha3']}" for g in og] == b["goes"], f"({len(og)})")
    say("Meteosat products", None if L is None else [f"{r['body']}|{r['ingested']}|{r['sha3']}" for r in select(rec, t1, G, L)[1]] == b["meteosat"], note); say("link to the previous window", b["previous"] == list(previous(w)))
    say("input hash", bc.sha3(canon(b)) == I["input_hash"] == P["body"]["input_hash"]); s = rec["slow_hash"]; f = fp("slow", w, "txt"); L0 = f.read_text().split(); t = time.time(); r = subprocess.run([str(SLOW), "verify", str(f), str(s["log2_steps"]), str(s["segments"]), str(threads)], capture_output=True, text=True)
    say("slow hash", r.stdout.strip() == "OK" and L0[0] == slow_start(I["input_hash"]) and L0[-1] == P["body"]["slow_end"], f"{r.stdout.strip()} ({(time.time() - t) / 60:.1f} min, {threads} threads)"); say("output", output(I["input_hash"], L0[-1]) == P["body"]["output"])
    try: os.environ.setdefault("OQS_INSTALL_PATH", "/opt/homebrew/opt/liboqs"); import oqs; g = P["signature"]; pk = next(ROOT.glob("*.pk")).read_bytes(); say("signature", oqs.Signature(g["alg"]).verify(canon(P["body"]), bytes.fromhex(g["value"]), pk))
    except Exception as e: say("signature", None, f"{type(e).__name__}")
    print("ALL PASS" if all(x is not False for x in R) else "FAILED"); sys.exit(0 if all(x is not False for x in R) else 1)


def report():
    import numpy as np
    rec, _ = recipe(); W = timedelta(minutes=rec["window_minutes"]); D = {k: {p.stem[len(k) + 1:]: load(p) for p in sorted((ROOT / k).glob(f"{k}_*.json"))} for k in ("notices", "early", "inputs", "pulses", "void")}; q = lambda v: "none" if not v else "median {:.0f} [IQR {:.0f}-{:.0f}], maximum {:.0f} (n = {})".format(*np.percentile(v, [50, 25, 75]), max(v), len(v))
    if not D["notices"]: return print("no notices yet")
    first, due = unwid(min(D["notices"])), now() - W - timedelta(hours=3); exp = max(int((due - first) / W) + 1, 0); all_w = [wid(first + k * W) for k in range(exp)]; P = {w: x["body"] for w, x in D["pulses"].items()}
    ch = [w for w, e in D["early"].items() if w in D["inputs"] and {(g["key"], g["stamp"], g["md5"]) for g in e["goes"]} - {(g["key"], g["stamp"], g["md5"]) for g in D["inputs"][w]["goes_raw"]}]; night = lambda w: (h := datetime.fromisoformat(P[w]["produced_at"].replace("Z", "+00:00")).astimezone().hour) >= 21 or h < 6
    S = {p.stem[8:]: load(p) for p in sorted((ROOT / "recheck").glob("recheck_*.json"))}
    M = [f"# Sibila® Beacon Open v1: pulses made, {now():%Y-%m-%d %H:%M} UTC", "", f"First window {bc.iso(first)}. Windows due (ended over 3 h ago): {exp}.", "", f"- Pulses: {sum(w in P for w in all_w)}; void: {sum(w in D['void'] for w in all_w)}; no notice: {sum(w not in D['notices'] for w in all_w)}; still waiting: {sum(w in D['notices'] and w not in P and w not in D['void'] for w in all_w)}.",
         f"- Minutes from the end of the window to the pulse: {q([p['minutes_after_window'] for p in P.values()])}.", f"- Slow hash, minutes, 06:00-21:00: {q([p['slow_seconds'] / 60 for w, p in P.items() if not night(w)])}.", f"- Slow hash, minutes, 21:00-06:00: {q([p['slow_seconds'] / 60 for w, p in P.items() if night(w)])}.",
         f"- GOES files never listed, per window: {q([i['goes_missing'] for i in D['inputs'].values()])}. Late files in all: {sum(len(i['late']) for i in D['inputs'].values())}.", f"- Windows whose Amazon stamps or contents changed after the first list: {len(ch)} of {len(D['early'])} {ch[:5]}.", f"- Countries per notice: {q([len(n['body']['stations']) for n in D['notices'].values()])}.",
         f"- Notices with fewer than {len(rec['timestamp_authorities'])} valid stamps: {sum(len(i['time_stamps']) < len(rec['timestamp_authorities']) for i in D['inputs'].values())} of {len(D['inputs'])}.", f"- Unsigned pulses: {sum(x['signature'] is None for x in D['pulses'].values())}. Repeated outputs: {len(P) - len({p['output'] for p in P.values()})}.", f"- Recomputed on a second machine: {len(S)} of {len(P)} pulses; failed: {[w for w, x in S.items() if not x['ok']] or 'none'}; minutes each: {q([x['total_minutes'] for x in S.values()])}.", "", "## Windows without a pulse", ""]
    M += [f"- {w}: {x['body']['reason']}" for w, x in D["void"].items()] or ["None."]; t = f"{now():%Y%m%dT%H%M%SZ}"; p = bc.DATA / "reports" / f"open_{t}.md"; bc.write_new(p, ("\n".join(M) + "\n").encode()); print("\n".join(M))


def preflight():
    rec, _ = recipe(); bad = 0; t1 = now().replace(minute=0, second=0, microsecond=0) - timedelta(hours=1); t0 = t1 - timedelta(hours=1)
    def signing():
        os.environ.setdefault("OQS_INSTALL_PATH", "/opt/homebrew/opt/liboqs"); import oqs; return next(a for a in oqs.get_enabled_sig_mechanisms() if a in ("SLH_DSA_PURE_SHA2_128S", "SLH-DSA-SHA2-128s", "SPHINCS+-SHA2-128s-simple"))
    def ts():
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.json"; f.write_text("preflight"); s = time_stamp(f, rec["timestamp_authorities"])
        if not any(x[2] for x in s): raise RuntimeError(f"no valid time stamp: {s}")
        return "; ".join(f"{u}: {'valid' if ok else 'NOT VALID'}" for u, _, ok in s)
    def st(): c = pick_stations(bc.metar_rows(bc.metar_snapshot()), countries(), "test", rec["stations"]["max_report_age_hours"], now()); assert len(c) > 50, f"only {len(c)} countries"; return f"{len(c)} countries report"
    def btc(): h = bc.btc_tip_height() - 5; return f"block {h}: {bc.btc_block_hash(h)[1]}"
    def goes(): g = goes_list(t0, t1); fetch_goes(g[:1]); fetch_goes(g[:1], True); return f"{len(g)} files; first one the same on Amazon and Google"
    def met(): r = li_rows(t0, t1, "--list"); assert r, "no products"; return f"{len(r)} products, last ingested {r[-1]['ingested']}"
    def slow(): r = subprocess.run([str(SLOW), "bench"], capture_output=True, text=True); ns = float(r.stdout); return f"{ns} ns per step; 2^{rec['slow_hash']['log2_steps']}: {ns * 2 ** rec['slow_hash']['log2_steps'] / 6e10:.0f} min"
    for n, f in (("post-quantum signature", signing), ("outside time stamps", ts), ("stations", st), ("Bitcoin", btc), ("GOES", goes), ("Meteosat", met), ("slow hash", slow)):
        try: print(f"OK    {n}: {f()}", flush=True)
        except Exception as e: bad += 1; print(f"FAIL  {n}: {type(e).__name__}: {e}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); g = ap.add_mutually_exclusive_group(required=True)
    for x in ("notice", "pulse", "report", "preflight"): g.add_argument(f"--{x}", action="store_true")
    g.add_argument("--verify", metavar="W"); ap.add_argument("--threads", type=int, default=4); a = ap.parse_args()
    verify(a.verify, a.threads) if a.verify else notice() if a.notice else pulse() if a.pulse else report() if a.report else preflight()
