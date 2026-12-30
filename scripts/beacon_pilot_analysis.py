#!/usr/bin/env python3
"""
Sibila® Beacon - how much of the lightning source stays unpredictable to named attackers.

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Inputs : data/pilot/*.npz (beacon_pilot_fetch.py). Attacker A4 needs an hourly lightning forecast, which is not distributed; without one it is left out.
Outputs: data/reports/pilot_analysis_<UTC>.md and .json (never overwritten).

ATTACKERS, each knowing everything the previous one knows, up to the flash before the one predicted
  A0 where flashes fell on the training days
  A1 + every earlier flash of the same satellite        (last 1, 3, 10, 100, 1000, 10^4, 10^5 flashes)
  A2 + time of day, the last hour, the same hour yesterday
  A3 + the other satellite's flashes of the last 10 and 60 minutes
  A4 + the hourly lightning forecast of an operational model (hour, and 3 h either side)
All latencies are ignored, which favours the attackers. Each attacker is a mixture of empirical distributions of these
data at nested resolutions, plain and as Polya trees (each cell shares its count among its parts); the weights are fitted by expectation-maximisation on the training days (to 3 Dec) and the
scores are computed only on the later days (4-9 Dec). No parametric distribution is assumed.
SCORES (bits per flash; chain rule: each flash is conditioned on all the earlier ones, so dependence is charged)
  average : mean of -log2 p(observed); median of the test days [lowest, highest day]
  guess   : -log2 of the mean probability of the attacker's best guess (average min-entropy)
  worst   : -log2 of the highest best-guess probability in the sampled flashes
  hit rate: how often the best guess was right in the same sample, with its 99% upper limit, and the same in bits
Where the hit rate gives fewer bits than the guess score, the hit rate is the one to trust.
A score is unpredictability to these attackers, an upper bound on that left to a better one. It is not a proof.
TARGETS  1 flash counts per cell and 10 min; 2 position at scales from 16 to 0.0625 degrees; 3 time, energy and the
  credited byte (low 8 bits of time XOR energy); 4 numerical share of the positions (GOES, 2 Dec);
  5 same flashes seen by both satellites.
CONTROLS (GOES positions) shuffled; shuffled in blocks of 5; planted pattern (every 4th flash copies the 3rd before it).
Windows with missing files are left out, never counted as zero.
Usage: beacon_pilot_analysis.py [--quick]     --quick: small samples, only to test that it runs
"""
import argparse, json, math, os, re, shutil, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SIBILA_BEACON_DATA", REPO / "data"))
FORECAST_A = Path(os.environ.get("FORECAST_A", DATA / "forecast_a"))      # operational lightning forecast, Spain and surroundings (not distributed)
FORECAST_B = Path(os.environ.get("FORECAST_B", DATA / "forecast_b"))      # operational lightning forecast, north-western South America (not distributed)
D0 = datetime(2026, 11, 27, tzinfo=timezone.utc); NDAY = 13; NTRAIN = 7      # 27 Nov-3 Dec train, 4-9 Dec test
NLEV = 9                                                                     # cell size 16/2^l degrees
IB = 25                                                                      # bits for the flash index in a sort key
OWN = (1, 3, 10, 100, 1000, 10_000, 100_000)
MARACAIBO = (-73.0, -70.0, 8.0, 11.5)   # lon, lat box around the basin; chosen by hand, not taken from a publication
rng = np.random.default_rng(20261229)
T0 = time.time()


def log(m): print(f"{datetime.now():%H:%M:%S} [{(time.time() - T0) / 60:5.1f} min] {m}", flush=True)


# ------------------------------------------------------------------------------------------------ data
def unsigned(a, m):
    return a.view(np.uint16).astype(np.int64) if a.dtype == np.int16 and m.get("_Unsigned", "").lower() == "true" else a


def load_goes():
    out = {k: [] for k in ("lat", "lon", "raw_t", "raw_e", "t", "pub")}; miss = []; info = set()
    for d in range(NDAY):
        z = np.load(DATA / "pilot" / f"goes_flash_{D0 + timedelta(d):%Y%m%d}.npz"); m = json.loads(str(z["meta"]))
        q = z["flash_quality_flag"] == 0; f0 = z["file_start_ms"].astype(np.int64); nf = z["n_flash"]
        mt = m["flash_time_offset_of_first_event"]; info.add((mt.get("scale_factor"), mt.get("add_offset")))
        rt = unsigned(z["flash_time_offset_of_first_event"], mt)
        pub = np.repeat(f0, nf) / 1000 + d * 86400.0
        out["raw_t"].append(rt[q]); out["raw_e"].append(unsigned(z["flash_energy"], m["flash_energy"])[q])
        out["t"].append((pub + rt * float(mt["scale_factor"]) + float(mt.get("add_offset", 0)))[q]); out["pub"].append(pub[q])
        out["lat"].append(z["flash_lat"][q]); out["lon"].append(z["flash_lon"][q])
        w = np.bincount((f0 // 600_000).clip(0, 143), minlength=144); miss.append(w == 30)
    if len(info) != 1: raise SystemExit(f"STOP: time scaling differs between days: {info}")
    g = {k: np.concatenate(v) for k, v in out.items()}; g["valid"] = np.concatenate(miss)
    lag = g["t"] - g["pub"]; g["lag"] = [float(np.percentile(lag, p)) for p in (0, 1, 50, 99, 100)]
    if g["lag"][1] < -10 or g["lag"][3] > 40: raise SystemExit(f"STOP: flash times do not fit their files: {g['lag']}")
    if np.any(np.diff(g["pub"]) < 0): raise SystemExit("STOP: GOES files out of order")
    return g


def load_li():
    seen, parts = set(), []
    for d in range(1, NDAY):
        z = np.load(DATA / "pilot" / f"li_flash_{D0 + timedelta(d):%Y%m%d}.npz"); m = json.loads(str(z["meta"]))
        base = re.search(r"since (\d{4}-\d\d-\d\d)[ T](\d\d:\d\d:\d\d)", m["flash_time"]["units"])
        off = (datetime.fromisoformat(f"{base[1]} {base[2]}+00:00") - D0).total_seconds()
        ft = z["flash_time"]; lat, lon, rad = z["latitude"], z["longitude"], z["radiance"]
        sc = lambda a, k: a * float(m[k].get("scale_factor", 1)) + float(m[k].get("add_offset", 0))
        e = np.cumsum(z["n_flash"]); s = e - z["n_flash"]
        for name, i, j in zip(z["product"], s, e):
            if str(name) in seen or j == i: continue
            seen.add(str(name)); t = ft[i:j].astype(np.float64) + off
            parts.append((float(np.median(t)), t, sc(lat[i:j], "latitude"), sc(lon[i:j], "longitude"),
                          unsigned(rad[i:j], m["radiance"]).astype(np.int64), ft[i:j].astype(np.float64)))
    parts.sort(key=lambda p: p[0]); g = {}
    n = [p[1].size for p in parts]; w = np.array([int(p[0] // 600) for p in parts])
    g["pub"] = np.repeat(w * 600.0, n); g["t"] = np.concatenate([p[1] for p in parts])
    g["lat"], g["lon"] = (np.concatenate([p[k] for p in parts]).astype(np.float32) for k in (2, 3))
    ft = np.concatenate([p[5] for p in parts]); g["raw_e"] = np.concatenate([p[4] for p in parts])
    g["raw_t"] = np.clip(np.round((g["t"] - g["pub"]) * 1e3) + 60_000, 0, 2 ** 20 - 1).astype(np.int64)     # ms in the product
    g["t01"] = np.round(ft * 1e4).astype(np.int64); g["valid"] = np.zeros(NDAY * 144, bool)
    g["valid"][w[(w >= 0) & (w < NDAY * 144)]] = True
    ok = np.isfinite(g["lat"]) & np.isfinite(g["lon"]) & (np.abs(g["lat"]) <= 90) & (g["pub"] >= 0) & (g["pub"] < NDAY * 86400)
    return {k: (v[ok] if k != "valid" else v) for k, v in g.items()}


def load_forecast(kind):
    """hourly lightning on 0.25-degree cells: F[hour since D0, iy, ix]; value for the hour that starts then"""
    import netCDF4
    H = NDAY * 24; notes = []; F = box = None
    def times(d, ref):
        v = d.variables.get("time")
        if v is not None and "since" in str(getattr(v, "units", "")):
            b = re.search(r"(\w+) since (\d{4}-\d\d-\d\d)[ T](\d\d:\d\d)", v.units); k = {"hours": 1, "minutes": 1 / 60, "seconds": 1 / 3600}[b[1]]
            h0 = (datetime.fromisoformat(f"{b[2]} {b[3]}+00:00") - D0).total_seconds() / 3600
            return np.asarray(v[:], float) * k + h0, "time variable"
        return (ref - D0).total_seconds() / 3600 + np.arange(d.dimensions["time"].size), "position in the file"
    for d in range(-1, NDAY):
        day = D0 + timedelta(d)
        if kind == "a":        # run of 12 UTC the day before, hours 12-36: the UTC day d+1
            ref = day + timedelta(hours=12); files = sorted(FORECAST_A.glob(f"{ref:%Y%m%d%H}/forecast_{ref:%Y%m%d%H}_*.nc"))
            files = [f for f in files if re.search(r"_(hres|m0\d)\.nc$", f.name)]; var, first = "total_flash_1h", 12
        else:                      # run of 00 UTC, hours 6-30
            ref = day; files = [f for f in [FORECAST_B / f"forecast_{ref:%Y%m%d}00.nc"] if f.exists()]; var, first = "lightning_total", 6
        if not files: notes.append(f"{ref:%d %b %H} UTC: no file"); continue
        for f in files:
            with netCDF4.Dataset(f) as nc:
                la, lo = (np.ma.filled(nc[k][:], np.nan).astype(float) for k in ("lat", "lon"))
                h, how = times(nc, ref); a = np.nan_to_num(np.ma.filled(nc[var][:], 0.0)).clip(0)
            if box is None:
                box = (np.nanmin(lo), np.nanmax(lo), np.nanmin(la), np.nanmax(la)); o = (int((box[2] + 96) * 4), int((box[0] + 192) * 4))
                F = np.zeros((H, int((box[3] + 96) * 4) - o[0] + 1, int((box[1] + 192) * 4) - o[1] + 1), np.float32); notes.append(f"hour taken from the {how}")
            iy = ((la + 96) * 4).astype(int) - o[0]; ix = ((lo + 192) * 4).astype(int) - o[1]
            r0 = (ref - D0).total_seconds() / 3600
            for k, hh in enumerate(h):
                s = int(round(hh)) - 1                                       # value of the hour ENDING at hh
                if first <= s - r0 < first + 24 and 0 <= s < H: np.add.at(F[s], (iy, ix), a[k] / len(files))
    if F is None: return None, notes, None
    empty = int((F.reshape(H, -1).sum(1) == 0).sum()); notes.append(f"{H - empty} of {H} hours with forecast lightning")
    return (F, o), notes, box


# ------------------------------------------------------------------------------------------------ positions
def grid(lat, lon, l):
    s = 16 / 2 ** l
    return ((lat.astype(np.float64) + 96) / s).astype(np.int64), ((lon.astype(np.float64) + 192) / s).astype(np.int64)


class Index:
    """number of flashes in a cell between two positions of the sequence"""
    def __init__(self, lat, lon):
        iy, ix = grid(lat, lon, NLEV - 1); i = np.arange(lat.size, dtype=np.int64); self.n = lat.size
        self.k = [np.sort((((iy >> (NLEV - 1 - l)) << 13 | (ix >> (NLEV - 1 - l))) << IB) | i) for l in range(NLEV)]

    def count(self, l, cell, lo, hi):
        return np.searchsorted(self.k[l], cell << IB | hi) - np.searchsorted(self.k[l], cell << IB | lo)


def hit_limit(h, n):
    """hit rate and its one-sided 99% upper limit (Clopper-Pearson)"""
    k = int(round(h * n)); lo, hi = h, 1.0
    if k >= n: return 1.0
    f = lambda p: sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p) + (n - j) * math.log1p(-p)) for j in range(k + 1))
    for _ in range(50):
        m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) > 0.01 else (lo, m)
    return hi


def hits(x):
    b = "none" if x["hit"] == 0 else f"{abs(np.log2(x['hit'])):.2f}"
    return f"{100 * x['hit']:.1f}% (up to {100 * hit_limit(x['hit'], x['n_guess']):.1f}%) | {b}"


def em(P, iters):
    w = np.full(P.shape[1], 1 / P.shape[1], np.float64)
    for _ in range(iters):
        q = P @ w; w = w * (P.T @ (1 / q)) / P.shape[0]
    return w


class Positions:
    def __init__(self, tgt, sel, other=None, fc=None, box=None):
        self.lat, self.lon, self.pub = tgt["lat"][sel], tgt["lon"][sel], tgt["pub"][sel]
        self.day = (self.pub // 86400).astype(int); self.ix = Index(self.lat, self.lon); self.fc = fc
        e = box or (self.lon.min(), self.lon.max(), self.lat.min(), self.lat.max())
        e = self.e = tuple(float(v) + d for v, d in zip(e, (-1e-4, 1e-4, -1e-4, 1e-4)))
        self.area = max((e[1] - e[0]) * (e[3] - e[2]), 1e-6); self.other = None
        if other is not None:
            m = (other["lon"] >= e[0]) & (other["lon"] <= e[1]) & (other["lat"] >= e[2]) & (other["lat"] <= e[3])
            if m.sum() > 1000:
                o = np.argsort(other["t"][m], kind="stable"); self.ot = other["t"][m][o]; self.other = Index(other["lat"][m][o], other["lon"][m][o])
        self.days = [d for d in range(NTRAIN) if (self.day == d).any()]
        if fc:
            F, (oy, ox) = fc; self.F = []; F = F.copy()                      # forecast outside the region is not used
            cy, cx = (np.arange(F.shape[1]) + oy + 0.5) / 4 - 96, (np.arange(F.shape[2]) + ox + 0.5) / 4 - 192
            F[:, (cy < e[2]) | (cy > e[3])] = 0; F[:, :, (cx < e[0]) | (cx > e[1])] = 0
            C = np.cumsum(np.concatenate([np.zeros((1,) + F.shape[1:], np.float32), F]), 0, dtype=np.float64)
            for l in range(7):
                k = 6 - l; y = (np.arange(F.shape[1]) + oy) >> k; x = (np.arange(F.shape[2]) + ox) >> k
                G = np.zeros((C.shape[0], y[-1] - y[0] + 1, x[-1] - x[0] + 1)); np.add.at(G, (slice(None), (y - y[0])[:, None], (x - x[0])[None]), C)
                self.F.append((G, y[0], x[0]))

    def size(self, cy, cx, r):
        """area, in square degrees, of the part of a cell that lies inside the region"""
        z = 16 / 2 ** r; y, x = cy * z - 96, cx * z - 192
        return np.maximum((np.minimum(y + z, self.e[3]) - np.maximum(y, self.e[2])).clip(0) * (np.minimum(x + z, self.e[1]) - np.maximum(x, self.e[0])).clip(0), 1e-12)

    def windows(self, i):
        """(attacker, [(index, lo, hi), ...]) summed over the list; i = position in the sequence of the flash predicted"""
        s = lambda t: np.searchsorted(self.pub, t); p = self.pub[i]; d = self.day[i]; tod = p - d * 86400.0; W = []
        def clim(f):
            L = []
            for x in self.days:
                lo, hi = f(x); own = d == x; L.append((self.ix, np.where(own, 0, lo), np.where(own, 0, hi)))
            return L
        W.append((0, clim(lambda x: (np.full(i.size, s(x * 86400.0)), np.full(i.size, s((x + 1) * 86400.0))))))
        for N in OWN: W.append((1, [(self.ix, np.maximum(i - N, 0), i)]))
        W.append((2, [(self.ix, s(p - 3600), i)])); W.append((2, [(self.ix, s(p - 88200), np.minimum(s(p - 84600), i))]))
        W.append((2, clim(lambda x: (s(x * 86400.0 + np.maximum(tod - 1800, 0)), s(x * 86400.0 + np.minimum(tod + 1800, 86400))))))
        if self.other:
            hi = np.searchsorted(self.ot, p)
            for T in (600, 3600): W.append((3, [(self.other, np.searchsorted(self.ot, p - T), hi)]))
        return W

    def comps(self, iy, ix, l, i):
        """matrix of component densities (probability per square degree) for cells of level l; labels (attacker, level)"""
        W = self.windows(i); u = 1 / self.area; cols, lab = [np.full(i.size, u, np.float32)], [(0, 0)]
        N = [np.maximum(sum(hi - lo for _, lo, hi in L), 0) for _, L in W]
        tree = [None] * len(W); up = [None] * len(W)
        for r in range(l + 1):
            cell = (iy >> (l - r)) << 13 | (ix >> (l - r)); a = self.size(iy >> (l - r), ix >> (l - r), r)
            for j, ((at, L), n) in enumerate(zip(W, N)):
                c = sum(x.count(r, cell, lo, hi) for x, lo, hi in L)
                tree[j] = (c + u * a) / (n + 1) if r == 0 else tree[j] * (c + a / ap) / (up[j] + 1); up[j] = c
                cols.append((tree[j] / a).astype(np.float32)); lab.append((at, r))
                cols.append(np.where(n > 0, c / np.maximum(n, 1) / a, u).astype(np.float32)); lab.append((at, r))
            if self.fc and r < 7:
                G, y0, x0 = self.F[r]; y, x = (iy >> (l - r)) - y0, (ix >> (l - r)) - x0
                ok = (y >= 0) & (y < G.shape[1]) & (x >= 0) & (x < G.shape[2]); y, x = np.where(ok, y, 0), np.where(ok, x, 0)
                h = (self.pub[i] // 3600).astype(int); tot = G.sum((1, 2)) if r == 0 else self._tot
                if r == 0: self._tot = tot
                for b in (0, 3):
                    lo, hi = np.maximum(h - b, 0), np.minimum(h + b + 1, G.shape[0] - 1); n = tot[hi] - tot[lo]
                    cols.append(np.where(n > 0, np.where(ok, G[hi, y, x] - G[lo, y, x], 0) / np.maximum(n, 1e-9) / a, u).astype(np.float32)); lab.append((4, r))
            ap = a
        return np.stack(cols, 1), np.array(lab)

    def pick(self, days, n):
        L = [np.flatnonzero(self.day == d) for d in days]; L = [x[x > 0] for x in L]; k = max(n // max(len(L), 1), 1)
        return np.sort(np.concatenate([rng.choice(x, min(k, x.size), replace=False) for x in L if x.size] or [np.zeros(0, int)]))

    def run(self, C, scales, guess):
        tr, te = self.pick(self.days, C["n"]), self.pick(range(NTRAIN, NDAY), C["n"]); L = NLEV - 1
        res = {"flashes_train": int((self.day < NTRAIN).sum()), "flashes_test": int((self.day >= NTRAIN).sum()), "scales": {}}
        if tr.size < 500 or te.size < 500: res["note"] = "too few flashes"; return res
        gy, gx = grid(self.lat, self.lon, L); P, lab = self.comps(gy[tr], gx[tr], L, tr); Q, _ = self.comps(gy[te], gx[te], L, te)
        g = self.pick(range(NTRAIN, NDAY), C["g"]); top = {}
        for l in scales:
            a = self.size(gy[te] >> (L - l), gx[te] >> (L - l), l); R = {"degrees": 16 / 2 ** l}; ws = {}
            for at in range(5):
                if at and not (lab[:, 0] == at).any(): continue
                m = (lab[:, 0] <= at) & (lab[:, 1] <= l); w = em(P[:, m], C["it"]); ws[at] = (m, w)
                b = -np.log2((Q[:, m] @ w) * a); per = [float(b[self.day[te] == d].mean()) for d in range(NTRAIN, NDAY) if (self.day[te] == d).any()]
                R[f"A{at}"] = {"average": float(np.median(per)), "days": per}
            if l in guess:
                ycl, xcl = gy >> (L - l), gx >> (L - l); base = self.day < NTRAIN
                v, c = np.unique((ycl << 13 | xcl)[base], return_counts=True); clim = v[np.argsort(-c)[:100]]
                cand, own = [], []
                for i in g:
                    s = max(i - 1000, 0); z = [(ycl[s:i] << 13 | xcl[s:i]), clim]
                    if self.other:
                        hi = np.searchsorted(self.ot, self.pub[i]); lo = max(np.searchsorted(self.ot, self.pub[i] - 600), hi - 300)
                        if hi > lo: z.append(self._ocell(l)[lo:hi])
                    if self.fc: z.append(self._ftop(l, int(self.pub[i] // 3600)))
                    q = np.unique(np.concatenate(z)); cand.append(q); own.append(np.full(q.size, i))
                pm = {at: np.zeros(g.size) for at in ws}; hit = {at: np.zeros(g.size, bool) for at in ws}
                for k in range(0, g.size, 60):
                    q, o = np.concatenate(cand[k:k + 60]), np.concatenate(own[k:k + 60]); M, lb = self.comps(q >> 13, q & 8191, l, o)
                    for at in ws:
                        m2 = (lb[:, 0] <= at); w = ws[at][1]; p = (M[:, m2] @ w) * self.size(q >> 13, q & 8191, l)
                        for j in range(k, min(k + 60, g.size)):
                            r = o == g[j]; b = np.argmax(np.where(r, p, -1)); pm[at][j] = p[b]; hit[at][j] = q[b] == (ycl[g[j]] << 13 | xcl[g[j]])
                for at in ws:
                    x = np.minimum(pm[at], 1); R[f"A{at}"].update(guess=float(-np.log2(x.mean())), worst=float(-np.log2(x.max())), hit=float(hit[at].mean()), n_guess=int(g.size))
            res["scales"][f"{16 / 2 ** l:g}"] = R
        return res

    def _ocell(self, l):
        if getattr(self, "_oc", (None,))[0] != l:
            k = self.other.k[NLEV - 1]; c = np.empty(self.other.n, np.int64); c[k & (2 ** IB - 1)] = k >> IB; s = NLEV - 1 - l
            self._oc = (l, ((c >> 13) >> s) << 13 | ((c & 8191) >> s))
        return self._oc[1]

    def _ftop(self, l, h):
        r = min(l, 6); G, y0, x0 = self.F[r]; f = G[h + 1] - G[h]; j = np.argsort(-f.ravel())[:50]; y, x = np.unravel_index(j, f.shape); s = l - r
        return ((y + y0) << s) << 13 | ((x + x0) << s)


# ------------------------------------------------------------------------------------------------ one-dimensional targets
def scalar(v, pub, bits, C, xor=False):
    """time, energy or byte of the next flash: A1 own past, A2 + clock hour. Values and changes from the previous flash."""
    day = (pub // 86400).astype(int); i0 = np.arange(v.size, dtype=np.int64); prev = np.concatenate([[0], v[:-1]]); off = 0 if xor else 2 ** bits
    dv = (v ^ prev) if xor else v - prev + off; levels = sorted({0, 2, 4, 6, 8, 10, 12, 14} & set(range(bits + 1)) | {bits})
    S = [[np.sort((x >> k) << IB | i0) for k in levels] for x in (v, dv)]; days = [d for d in range(NTRAIN) if (day == d).any()]
    s = lambda t: np.searchsorted(pub, t); u = 2.0 ** -bits
    def comps(x, i):
        p = pub[i]; d = day[i]; tod = p - d * 86400.0; W = [(1, [(np.maximum(i - N, 0), i)]) for N in (10, 100, 1000, 10_000, 100_000)]
        for at, f in ((1, lambda z: (np.full(i.size, s(z * 86400.0)), np.full(i.size, s((z + 1) * 86400.0)))),
                      (2, lambda z: (s(z * 86400.0 + np.maximum(tod - 1800, 0)), s(z * 86400.0 + np.minimum(tod + 1800, 86400))))):
            W.append((at, [tuple(np.where(d == z, 0, e) for e in f(z)) for z in days]))
        cols, lab = [np.full(i.size, u, np.float32)], [1]
        for q, idx in ((x, S[0]), ((x ^ prev[i]) if xor else x - prev[i] + off, S[1])):
            tree = [None] * len(W); up = [None] * len(W); kp = bits
            for k, K in sorted(zip(levels, idx), key=lambda z: -z[0]):
                c = (q >> k) << IB; b = 2.0 ** (k - kp)
                for j, (at, L) in enumerate(W):
                    n = sum(hi - lo for lo, hi in L); m = sum(np.searchsorted(K, c | hi) - np.searchsorted(K, c | lo) for lo, hi in L)
                    tree[j] = (m + 1) / (n + 2) if up[j] is None else tree[j] * (m + b) / (up[j] + 1); up[j] = m
                    cols.append((tree[j] / 2 ** k).astype(np.float32)); lab.append(at)
                    cols.append(np.where(n > 0, m / np.maximum(n, 1) / 2 ** k, u).astype(np.float32)); lab.append(at)
                kp = k
        return np.stack(cols, 1), np.array(lab)
    def pick(ds, n):
        L = [np.flatnonzero(day == d) for d in ds]; L = [x[x > 0] for x in L if x.size]
        return np.sort(np.concatenate([rng.choice(x, min(n // len(L), x.size), replace=False) for x in L]))
    tr, te, g = pick(days, C["n"]), pick(range(NTRAIN, NDAY), C["n"]), pick(range(NTRAIN, NDAY), C["g"]); P, lab = comps(v[tr], tr); Q, _ = comps(v[te], te)
    clim = np.unique(v[day < NTRAIN], return_counts=True); clim = clim[0][np.argsort(-clim[1])[:200]]; out = {}
    cand = [np.arange(256) if xor else np.unique(np.concatenate([v[max(i - 1000, 0):i], (prev[i] + dv[max(i - 1000, 0):i] - off).clip(0, 2 ** bits - 1), clim])) for i in g]
    for at in (1, 2):
        m = lab <= at; w = em(P[:, m], C["it"]); b = -np.log2(Q[:, m] @ w); per = [float(b[day[te] == d].mean()) for d in range(NTRAIN, NDAY) if (day[te] == d).any()]
        pm, hit = [], []
        for i, q in zip(g, cand):
            p = comps(q, np.full(q.size, i))[0][:, m] @ w; j = int(np.argmax(p)); pm.append(min(p[j], 1)); hit.append(q[j] == v[i])
        out[f"A{at}"] = dict(average=float(np.median(per)), days=per, guess=float(-np.log2(np.mean(pm))), worst=float(-np.log2(np.max(pm))), hit=float(np.mean(hit)), n_guess=len(g))
    return out


# ------------------------------------------------------------------------------------------------ counts
def counts(tgt, sel, l, C, other=None, fc=None):
    """class of the number of flashes in a cell in the next 10 minutes (0, 1, 2-3, 4-7, ...)"""
    W, K = NDAY * 144, 13; w = (tgt["pub"][sel] // 600).astype(int); iy, ix = grid(tgt["lat"][sel], tgt["lon"][sel], l); c = iy << 13 | ix
    cells = np.unique(c[w < NTRAIN * 144]); 
    def table(cc, ww):
        j = np.searchsorted(cells, cc).clip(0, cells.size - 1); ok = (cells[j] == cc) & (ww >= 0) & (ww < W); A = np.zeros((W, cells.size), np.int32)
        np.add.at(A, (ww[ok], j[ok]), 1); return A
    cls = lambda A: np.minimum(np.floor(np.log2(np.maximum(A, 0.5))).astype(int) + 1, K - 1).clip(0).astype(np.int8)
    Y = cls(table(c, w)); nb = np.zeros_like(Y)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                q = ((cells >> 13) + dy) << 13 | ((cells & 8191) + dx); j = np.searchsorted(cells, q).clip(0, cells.size - 1); nb = np.maximum(nb, np.where(cells[j] == q, Y[:, j], 0))
    X = {}; hod = (np.arange(W) % 144) // 6; lag = lambda A, k: np.concatenate([np.zeros((k, A.shape[1]), A.dtype), A[:-k]])
    p1, p2 = lag(Y, 1), lag(Y, 2); X[1] = [(p1,), (p1, p2), (p1, lag(nb, 1))]; X[2] = [(p1, np.repeat(hod[:, None], cells.size, 1)), (p1, lag(Y, 144))]
    val = tgt["valid"]; ok = val & lag(val[:, None], 1)[:, 0] & lag(val[:, None], 2)[:, 0]; ok[:145] = False
    if other is not None:
        o = cls(table((lambda g: g[0] << 13 | g[1])(grid(other["lat"], other["lon"], l)), (other["t"] // 600).astype(int))); X[3] = [(p1, lag(o, 1))]; ok &= lag(other["valid"][:, None], 1)[:, 0]
    if fc:
        F, (oy, ox) = fc; k = 6 - l; G = np.zeros((F.shape[0], cells.size)); y, x = np.meshgrid((np.arange(F.shape[1]) + oy) >> k, (np.arange(F.shape[2]) + ox) >> k, indexing="ij")
        j = np.searchsorted(cells, (y << 13 | x).ravel()).clip(0, cells.size - 1); u = cells[j] == (y << 13 | x).ravel(); np.add.at(G.T, j[u], F.reshape(F.shape[0], -1).T[u])
        X[4] = [(p1, np.repeat(cls(np.ceil(G)), 6, 0))]
    X[0] = [()]; day = np.arange(W) // 144; half = [d for d in range(NTRAIN) if ok[day == d].any()]; A, B = half[: (len(half) + 1) // 2], half[(len(half) + 1) // 2:]
    def rows(ds, n):
        t = np.flatnonzero(ok & np.isin(day, ds)); return rng.choice(t, n), rng.integers(0, cells.size, n)
    def prob(ds, t, q):
        r = np.flatnonzero(ok & np.isin(day, ds)); out = []
        for at in sorted(X):
            for ctx in X[at]:
                a = [np.zeros((1, 1), int)] if not ctx else ctx; f = lambda T, Q: sum((x[T, Q].astype(np.int64)) * 24 ** m for m, x in enumerate(ctx)) if ctx else 0
                code = (np.stack([x[r].astype(np.int64) * 24 ** m for m, x in enumerate(ctx)]).sum(0) if ctx else np.zeros((r.size, cells.size), np.int64)); size = 24 ** max(len(ctx), 1)
                H = np.bincount((code * K + Y[r]).ravel(), minlength=size * K).reshape(size, K) + 1 / K; H /= H.sum(1, keepdims=True); out.append((at, H[f(t, q) if ctx else np.zeros(t.size, int)]))
        return np.array([o[0] for o in out]), np.stack([o[1] for o in out], 1)
    tb, qb = rows(B, C["n"]); lab, PB = prob(A, tb, qb); te, qe = rows(range(NTRAIN, NDAY), C["n"]); _, PE = prob(half, te, qe); r = np.arange(tb.size); act = p1[te, qe] > 0
    out = {"degrees": 16 / 2 ** l, "cells": int(cells.size), "windows_used": int(ok.sum()), "active_share": float(act.mean())}
    for at in sorted(X):
        m = lab <= at; wt = em(PB[r, :, Y[tb, qb]][:, m], C["it"]); p = np.einsum("nck,c->nk", PE[:, m], wt); b = -np.log2(p[r, Y[te, qe]])
        out[f"A{at}"] = dict(average=float(b.mean()), active=float(b[act].mean()) if act.any() else None, guess_active=float(-np.log2(p[act].max(1).mean())) if act.any() else None,
                             days=[float(b[day[te] == d].mean()) for d in range(NTRAIN, NDAY) if (day[te] == d).any()])
    return out


# ------------------------------------------------------------------------------------------------ numerical share, both satellites
def numerical():
    d = "20261202"; a = np.load(DATA / "pilot" / f"goes_flash_{d}.npz"); b = np.load(DATA / "pilot" / f"goes_tree_{d}.npz"); m = json.loads(str(b["meta"]))
    if a["file_start_ms"].shape != b["file_start_ms"].shape or np.any(a["file_start_ms"] != b["file_start_ms"]): return {"note": "flash and event files differ; not computed"}
    F = lambda n: np.repeat(np.arange(n.size, dtype=np.int64), n) << 16; U = lambda x: x.astype(np.int64) & 0xFFFF
    val = lambda k: (unsigned(b[k], m[k]) * float(m[k].get("scale_factor", 1)) + float(m[k].get("add_offset", 0))).astype(np.float64)
    fk = F(a["n_flash"]) | U(a["flash_id"]); gk = F(b["n_group"]) | U(b["group_id"]); gp = F(b["n_group"]) | U(b["group_parent_flash_id"]); ek = F(b["n_event"]) | U(b["event_parent_group_id"])
    og = np.argsort(gk); j = np.searchsorted(gk[og], ek).clip(0, gk.size - 1); okg = gk[og][j] == ek; ef = gp[og][j]
    of = np.argsort(fk); jf = np.searchsorted(fk[of], ef).clip(0, fk.size - 1); ok = okg & (fk[of][jf] == ef); fl = of[jf]; n = fk.size; out = {"flashes": int(n), "events_matched": float(ok.mean())}
    ne = np.bincount(fl[ok], minlength=n); px = U(b["event_lat"]) << 16 | U(b["event_lon"]); o = np.lexsort((px[ok], fl[ok])); fs, ps = fl[ok][o], px[ok][o]
    new = np.ones(fs.size, bool); new[1:] = (fs[1:] != fs[:-1]) | (ps[1:] != ps[:-1]); npx = np.bincount(fs[new], minlength=n); out["one_pixel_share"] = float((npx == 1).mean()); out["median_pixels"] = float(np.median(npx[npx > 0]))
    e = val("event_energy")[ok]; best = None; q = (ne > 0) & (a["flash_quality_flag"] == 0)
    for name, x in (("events", None), ("groups", 1)):
        for wt in ("energy", "equal"):
            if x is None: idx, v, z = fl[ok], val("event_lat")[ok], e if wt == "energy" else np.ones(ok.sum())
            else:
                jj = np.searchsorted(fk[of], gp).clip(0, n - 1); k = fk[of][jj] == gp; idx, v, z = of[jj][k], val("group_lat")[k], val("group_energy")[k] if wt == "energy" else np.ones(k.sum())
            s = np.bincount(idx, z, n); c = np.divide(np.bincount(idx, z * v, n), s, out=np.full(n, np.nan), where=s > 0); err = np.abs(c - a["flash_lat"])[q & np.isfinite(c)]
            r = (float(np.median(err)), f"{name}, {wt} weights", c); out[f"median_error_m ({r[1]})"] = r[0] * 111195; best = r if best is None or r[0] < best[0] else best
    c = best[2]; g = q & np.isfinite(c); f32 = np.asarray(a["flash_lat"], np.float32); ulp = np.abs(np.spacing(f32[g])); u = np.abs(c[g] - f32[g]) / ulp
    out.update(best_recipe=best[1], median_error_steps=float(np.median(u)), share_within_1_step=float((u <= 1).mean()), share_within_256_steps=float((u <= 256).mean()))
    low = (f32.view(np.uint32) & 255).astype(np.int64); iy, ix = grid(f32, np.asarray(a["flash_lon"]), 8)
    for name, s in (("one pixel", q & (npx == 1)), ("several pixels", q & (npx > 1))):
        cell = (iy << 13 | ix)[s]; v, inv, c = np.unique(cell, return_inverse=True, return_counts=True); k = c[inv] >= 20
        if k.sum() < 1000: out[f"low8_{name}"] = None; continue
        t = np.unique(inv[k] << 8 | low[s][k], return_counts=True); mx = np.zeros(v.size); np.maximum.at(mx, t[0] >> 8, t[1]); u = np.unique(inv[k])
        ref = np.unique(inv[k] << 8 | rng.integers(0, 256, k.sum()), return_counts=True); mr = np.zeros(v.size); np.maximum.at(mr, ref[0] >> 8, ref[1])
        out[f"low8_{name}"] = {"flashes": int(k.sum()), "guess_bits_given_cell": float(-np.log2(mx[u].sum() / c[u].sum())), "same_for_random_bytes": float(-np.log2(mr[u].sum() / c[u].sum()))}
    return out


def coincidence(G, L, cells2, C):
    c = (lambda g: g[0] << 13 | g[1])(grid(G["lat"], G["lon"], 3)); s = np.flatnonzero(np.isin(c, cells2) & (G["pub"] >= 86400)); s = np.sort(rng.choice(s, min(C["n"], s.size), replace=False)); o = np.argsort(L["t"]); t, la, lo = L["t"][o], L["lat"][o], L["lon"][o]
    out = {"flashes": int(s.size)}
    for w in (0.01, 0.1, 0.5):
        for name, sh in (("real", 0.0), ("shifted_60s", 60.0)):
            a, b = np.searchsorted(t, G["t"][s] + sh - w), np.searchsorted(t, G["t"][s] + sh + w); hit = 0
            for i, x, y in zip(s, a, b): hit += bool(y > x and np.any((np.abs(la[x:y] - G["lat"][i]) < 0.5) & (np.abs(lo[x:y] - G["lon"][i]) < 0.5)))
            out[f"{name}_{w}s"] = hit / max(s.size, 1)
    return out


# ------------------------------------------------------------------------------------------------ report
def tab_pos(r):
    if "note" in r: return [f"Not computed: {r['note']} ({r['flashes_train']} training, {r['flashes_test']} test flashes)."]
    at = [a for a in ("A0", "A1", "A2", "A3", "A4") if a in next(iter(r["scales"].values()))]; L = [f"{r['flashes_train']:,} training and {r['flashes_test']:,} test flashes. Average bits per flash: median of the test days [lowest, highest].", "", "| Cell (degrees) | " + " | ".join(at) + " |", "|---|" + "---|" * len(at)]
    for s, x in r["scales"].items(): L.append(f"| {s} | " + " | ".join(f"{x[a]['average']:.2f} [{min(x[a]['days']):.2f}, {max(x[a]['days']):.2f}]" for a in at) + " |")
    L += ["", "| Cell (degrees) | Attacker | Guess (bits) | Worst (bits) | Hit rate | From hits (bits) | Sampled |", "|---|---|---|---|---|---|---|"]
    for s, x in r["scales"].items():
        for a in at:
            if "guess" in x[a]: L.append(f"| {s} | {a} | {x[a]['guess']:.2f} | {x[a]['worst']:.2f} | {hits(x[a])} | {x[a]['n_guess']} |")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--quick", action="store_true"); q = ap.parse_args().quick
    C = dict(n=6000, g=60, it=60) if q else dict(n=60_000, g=600, it=200); J = {"quick": q, "settings": C, "maracaibo_box": MARACAIBO}; M = []
    log("loading"); G, L = load_goes(), load_li(); log(f"GOES {G['lat'].size:,} flashes, Meteosat {L['lat'].size:,}")
    FS, ns, bs = load_forecast("a"); FN, nn, bn = load_forecast("b"); J["forecast_notes"] = {"a": ns, "b": nn}; log(f"forecasts: a {ns}; b {nn}")
    inb = lambda g, b: (g["lon"] >= b[0]) & (g["lon"] <= b[1]) & (g["lat"] >= b[2]) & (g["lat"] <= b[3]); allb = lambda g: np.ones(g["lat"].size, bool)
    tr = lambda g: np.unique((lambda x: x[0] << 13 | x[1])(grid(g["lat"][g["pub"] < NTRAIN * 86400], g["lon"][g["pub"] < NTRAIN * 86400], 3))); both = np.intersect1d(tr(G), tr(L)); cg = (lambda x: x[0] << 13 | x[1])(grid(G["lat"], G["lon"], 3))
    regs = [("GOES, full view", G, allb(G), None, None, None), ("Meteosat, full view", L, allb(L), None, None, None), ("GOES, area seen by both satellites", G, np.isin(cg, both), L, None, None)]
    if bn: regs += [("GOES, north-western South America", G, inb(G, bn), L, FN, bn), ("GOES, Lake Maracaibo", G, inb(G, MARACAIBO), L, FN, MARACAIBO)]
    if bs: regs += [("Meteosat, Spain and surroundings", L, inb(L, bs), G, FS, bs)]
    sc, gu = range(NLEV), (3, 5, 7, 8); J["positions"], J["counts"], J["controls"], J["scalars"] = {}, {}, {}, {}
    for name, g, s, o, f, b in regs:
        log(f"positions: {name} ({int(s.sum()):,})"); J["positions"][name] = Positions(g, s, o, f, b).run(C, sc, gu)
        if "Maracaibo" not in name:
            for l in (3, 5): J["counts"][f"{name}, {16 / 2 ** l:g} degrees"] = counts(g, s, l, C, o, f)
    log("controls"); g = {k: G[k] for k in ("lat", "lon", "pub")}; day = (G["pub"] // 86400).astype(int); idx = np.arange(day.size)
    def shuffled(b):
        p = idx.copy()
        for d in range(NDAY):
            x = idx[day == d]; n = x.size // b * b; p[x[:n]] = x[:n].reshape(-1, b)[rng.permutation(n // b)].ravel()
        return p
    pl = idx.copy(); k = (idx % 4 == 3); pl[k] = idx[k] - 3
    for name, p in (("shuffled", shuffled(1)), ("shuffled in blocks of 5", shuffled(5)), ("planted pattern", pl)): J["controls"][name] = Positions({"lat": G["lat"][p], "lon": G["lon"][p], "pub": G["pub"]}, allb(G)).run(C, (3, 5, 8), (8,)); log(f"  {name} done")
    log("time, energy, credited byte")
    for n, v, pb, bits, x in (("GOES time (steps of the file, about 0.38 ms)", G["raw_t"], G["pub"], 16, 0), ("GOES energy (steps of the file)", G["raw_e"], G["pub"], 16, 0), ("GOES credited byte (time XOR energy)", (G["raw_t"] ^ G["raw_e"]) & 255, G["pub"], 8, 1),
                              ("Meteosat time (1 ms)", L["raw_t"], L["pub"], 20, 0), ("Meteosat radiance (steps of the file)", L["raw_e"], L["pub"], 20, 0), ("Meteosat credited byte (time in 0.1 ms XOR radiance)", (L["t01"] ^ L["raw_e"]) & 255, L["pub"], 8, 1)):
        v = np.asarray(v, np.int64)
        if v.min() < 0 or v.max() >= 2 ** bits: J["scalars"][n] = {"note": f"values {v.min()}..{v.max()} outside the expected range"}; log(f"  {n}: {J['scalars'][n]}"); continue
        J["scalars"][n] = scalar(v, pb, bits, C, bool(x)); log(f"  {n} done")
    log("numerical share"); J["numerical"] = numerical(); log("both satellites"); J["coincidence"] = coincidence(G, L, both, C); J["time_check_s"] = G["lag"]
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"; R = DATA / "reports"; R.mkdir(parents=True, exist_ok=True)
    M += [f"# Sibila® Beacon pilot: analysis {stamp}", "", "Status: " + ("QUICK TEST, NOT RESULTS" if q else "COMPLETE"), "", "Scores are unpredictability to the named attackers (script header); a better attacker could leave less. Training 27 Nov-3 Dec, scores 4-9 Dec 2026. Forecast attacker: the run that covers each hour, without waiting for it to be delivered.", "", f"Forecast files: a {ns}; b {nn}.", f"Flash time minus file start, GOES (s; minimum, 1%, median, 99%, maximum): {[round(x, 3) for x in G['lag']]}.", "", "## 1. Flash position"]
    for n, r in J["positions"].items(): M += ["", f"### {n}", "", *tab_pos(r)]
    M += ["", "## 2. Controls (GOES positions)"]
    for n, r in J["controls"].items(): M += ["", f"### {n}", "", *tab_pos(r)]
    M += ["", "## 3. Time, energy and credited byte of a flash", "", "| Quantity | Attacker | Average (bits) | Guess (bits) | Worst (bits) | Hit rate | From hits (bits) |", "|---|---|---|---|---|---|---|"]
    for n, r in J["scalars"].items(): M += [f"| {n} | | {r['note']} | | | | |"] if "note" in r else [f"| {n} | {a} | {x['average']:.2f} [{min(x['days']):.2f}, {max(x['days']):.2f}] | {x['guess']:.2f} | {x['worst']:.2f} | {hits(x)} |" for a, x in r.items()]
    M += ["", "## 4. Flash counts per cell in the next 10 minutes (bits per cell; active = lightning in the previous 10 minutes)", "", "| Region | Attacker | Average, all cells | Average, active cells | Guess, active cells |", "|---|---|---|---|---|"]
    fm = lambda x: "-" if x is None else f"{x:.3f}"
    for n, r in J["counts"].items(): M += [f"| {n} | {a} | {fm(r[a]['average'])} | {fm(r[a]['active'])} | {fm(r[a]['guess_active'])} |" for a in ("A0", "A1", "A2", "A3", "A4") if a in r]
    M += ["", "## 5. Numerical share of GOES positions, 2 Dec 2026", "", *[f"- {k}: {v}" for k, v in J["numerical"].items()], "", "## 6. GOES flashes with a Meteosat flash within 0.5 degrees and a given time (share)", "", *[f"- {k}: {v}" for k, v in J["coincidence"].items()], ""]
    (R / f"pilot_analysis_{stamp}.json").write_text(json.dumps(J, indent=1)); md = R / f"pilot_analysis_{stamp}.md"; md.write_text("\n".join(M))
    log(f"DONE: {md}")


if __name__ == "__main__": main()
