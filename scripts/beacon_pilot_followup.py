#!/usr/bin/env python3
"""
Sibila® Beacon - faulty spots, shuffled data, numerical digits and forecasts ahead.

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Reuses beacon_pilot_analysis.py. Part 5 needs an operational lightning forecast, which is not distributed; without one it is left out.
Outputs: data/reports/pilot_followup_<UTC>.md and .json (never overwritten).

  1 FIXED SPOTS  the most active 0.125-degree cells of each satellite, with what tells lightning from an artefact: days and
    10-minute windows active, hours of the day, energy, and how many flashes the other satellite also saw.
    Rule for leaving a cell out, set on the training days only: more flashes, or more active 10-minute windows, than
    99.99% of the occupied cells. The 8 cells around it are left out too. The rule marks extreme cells and can
    take real storms with it; it does not prove that they are artefacts.
  2 SCORES WITHOUT THEM  position scores of GOES (full view, and area seen by both satellites) repeated without those cells.
  3 SHUFFLE ACROSS DAYS  positions exchanged over the whole period. Attacker A1 should then gain nothing over A0.
  4 NUMERICAL SHARE OF TIME AND ENERGY  GOES, 2 Dec: flash time and energy recomputed from the events; the camera frame
    interval found from the times themselves; bits left in the credited byte for someone who knows the flash time to
    within one cycle of its low 8 bits (about 0.1 s) and the frame timing. Frame interval of Meteosat likewise.
  5 FORECASTS AHEAD  lightning per cell and hour in north-western South America, 1 to 24 h ahead. Issue time = valid hour less the
    lead. C0 cell climatology and hour of day (training days); C1 + observations up to the issue time; C2 + the latest
    forecast started by then (delivery time ignored, which favours the forecast). Bits per cell and hour, and area under
    the ROC curve (relative operating characteristic; 0.5 = no discrimination) for "at least one flash".
Usage: beacon_pilot_followup.py [--quick]     --quick: small samples, only to test that it runs
"""
import argparse, json, re, shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import beacon_pilot_analysis as B
from beacon_pilot_analysis import D0, DATA, NDAY, NTRAIN, FORECAST_B, em, grid, log, rng, unsigned

LEADS = (1, 3, 6, 12, 24)


def cells(g, l=7): return (lambda x: x[0] << 13 | x[1])(grid(g["lat"], g["lon"], l))


def matched(g, s, o, sh=0.0, w=0.5):
    """share of flashes s of g with a flash of the other satellite within 0.5 degrees and w seconds"""
    if "_o" not in o: j = np.argsort(o["t"]); o["_o"] = (o["t"][j], o["lat"][j], o["lon"][j])
    t, la, lo = o["_o"]; a, b = np.searchsorted(t, g["t"][s] + sh - w), np.searchsorted(t, g["t"][s] + sh + w)
    return float(np.mean([y > x and bool(np.any((np.abs(la[x:y] - g["lat"][i]) < 0.5) & (np.abs(lo[x:y] - g["lon"][i]) < 0.5))) for i, x, y in zip(s, a, b)]))


def spots(g, other):
    c = cells(g); win = (g["pub"] // 600).astype(np.int64); day = win // 144; u, inv, n = np.unique(c, return_inverse=True, return_counts=True)
    def active(x, m):
        k = np.unique(inv[m].astype(np.int64) << 12 | x[m]) >> 12; return np.bincount(k, minlength=u.size)
    tr = day < NTRAIN; wt, nt = active(win, tr), np.bincount(inv[tr], minlength=u.size); wa, da = active(win, np.ones(c.size, bool)), active(day, np.ones(c.size, bool))
    lim, lin = (float(np.quantile(x[x > 0], 0.9999)) for x in (wt, nt)); out = (wt > lim) | (nt > lin); em_all = float(np.median(g["raw_e"])); T = []
    order = np.argsort(-n)[:12]; order = np.unique(np.concatenate([order, np.flatnonzero(out)[np.argsort(-n[out])][:20]])); order = order[np.argsort(-n[order])]
    ok = other["valid"]
    for k in order:
        i = np.flatnonzero(inv == k); h = (g["pub"][i] % 86400 // 3600).astype(int); hh = np.bincount(h, minlength=24); s = np.sort(rng.choice(i, min(2000, i.size), replace=False)); s = s[ok[win[s]]]
        T.append(dict(lat=float(np.median(g["lat"][i])), lon=float(np.median(g["lon"][i])), flashes=int(n[k]), share=float(n[k] / c.size), days=int(da[k]), windows=int(wa[k]), hours_active=int((hh > 0).sum()), busiest_hour_utc=int(hh.argmax()),
                      busiest_hour_share=float(hh.max() / i.size), distinct_positions=int(np.unique(np.stack([g["lat"][i], g["lon"][i]]), axis=1).shape[1]), energy_ratio=float(np.median(g["raw_e"][i]) / max(em_all, 1)),
                      matched=matched(g, s, other) if s.size else None, by_chance=matched(g, s, other, 60.0) if s.size else None, left_out=bool(out[k])))
    bad = u[out]; nb = np.unique(np.concatenate([bad + dy * 8192 + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)])) if bad.size else bad
    drop = np.isin(c, nb); inside = np.isin(c, bad)
    return T, drop, inside, dict(windows_limit=lim, flashes_limit=lin, cells_left_out=int(bad.size), flashes_left_out=int(drop.sum()), share_left_out=float(drop.mean()))


# ------------------------------------------------------------------------------------------------ time and energy
def frame(times, step, span, fmin, fmax):
    """dominant frame frequency (Hz) of a list of time arrays: summed periodogram of their histograms; peak and its height"""
    n = int(span / step); P = 0
    for t in times:
        h = np.bincount(np.clip(np.round((t - t.min()) / step).astype(np.int64), 0, n - 1), minlength=n) > 0; P = P + np.abs(np.fft.rfft(h.astype(float))) ** 2
    f = np.fft.rfftfreq(n, step); m = (f >= fmin) & (f <= fmax); k = np.flatnonzero(m)[np.argmax(P[m])]
    return float(f[k]), float(P[k] / np.median(P[m]))


def concentration(t, f0, df):
    """how tightly times sit on frames (0 none, 1 exact), with the frequency refined around f0; the refined frequency"""
    x = t - t.min(); F = np.linspace(f0 - df, f0 + df, 81); R = np.abs(np.exp(-2j * np.pi * F[:, None] * x[None]).mean(1)); k = int(R.argmax()); return float(R[k]), float(F[k])


def numerical(L, nfile):
    d = "20261202"; a = np.load(DATA / "pilot" / f"goes_flash_{d}.npz"); b = np.load(DATA / "pilot" / f"goes_tree_{d}.npz"); m, ma = json.loads(str(b["meta"])), json.loads(str(a["meta"]))
    if a["file_start_ms"].shape != b["file_start_ms"].shape or np.any(a["file_start_ms"] != b["file_start_ms"]): return {"note": "flash and event files differ; not computed"}
    F = lambda n: np.repeat(np.arange(n.size, dtype=np.int64), n) << 16; U = lambda x: x.astype(np.int64) & 0xFFFF; sc = lambda z, k, q: unsigned(z[k], q[k]) * float(q[k].get("scale_factor", 1)) + float(q[k].get("add_offset", 0))
    fk = F(a["n_flash"]) | U(a["flash_id"]); gk = F(b["n_group"]) | U(b["group_id"]); gp = F(b["n_group"]) | U(b["group_parent_flash_id"]); ek = F(b["n_event"]) | U(b["event_parent_group_id"])
    og = np.argsort(gk); j = np.searchsorted(gk[og], ek).clip(0, gk.size - 1); ok = gk[og][j] == ek; ef = gp[og][j]; of = np.argsort(fk); jf = np.searchsorted(fk[of], ef).clip(0, fk.size - 1); ok &= fk[of][jf] == ef; fl = of[jf]; n = fk.size
    q = (a["flash_quality_flag"] == 0) & (np.bincount(fl[ok], minlength=n) > 0); tk = "flash_time_offset_of_first_event"; step = float(ma[tk]["scale_factor"]); es = float(ma["flash_energy"]["scale_factor"])
    et = sc(b, "event_time_offset", m); first = np.full(n, np.inf); np.minimum.at(first, fl[ok], et[ok]); dt = np.abs(first - sc(a, tk, ma))[q] / step
    de = np.abs(np.bincount(fl[ok], sc(b, "event_energy", m)[ok], n) - sc(a, "flash_energy", ma))[q] / es
    out = {"GOES flashes": int(q.sum()), "time step (ms)": step * 1e3, "flash time equals first event: within 1 step (share)": float((dt <= 1.01).mean()), "same: median error (steps)": float(np.median(dt)),
           "flash energy equals sum of its events: within 1 step (share)": float((de <= 1.01).mean()), "same: median error (steps)  ": float(np.median(de)), "distinct event energies in the day": int(np.unique(b["event_energy"]).size)}
    ends = np.cumsum(b["n_event"]); sel = np.flatnonzero(b["n_event"] >= max(np.median(b["n_event"]), 20)); sel = np.sort(rng.choice(sel, min(nfile, sel.size), replace=False)); T = [np.unique(et[ends[i] - b["n_event"][i]:ends[i]]) for i in sel]
    if not T: return {**out, "note": "too few events per file for the frame interval"}
    f0, pk = frame(T, step, 26.0, 200, 0.49 / step); R = [concentration(t[:: max(t.size // 1500, 1)], f0, 0.1) for t in T]; fr = float(np.median([r[1] for r in R])); per = 1 / fr / step
    out.update({"frame frequency found (Hz)": fr, "frame interval (ms)": 1e3 / fr, "peak height over the median of the spectrum": pk, "times sit on frames, 0 none to 1 exact (median file)": float(np.median([r[0] for r in R])), "steps per frame": per})
    e = np.bincount(unsigned(a["flash_energy"], ma["flash_energy"])[q] & 255, minlength=256) / q.sum(); I = np.arange(256)[:, None] ^ np.arange(256)[None]; g = []
    for ph in rng.random(400) * per:
        x = np.floor(ph + np.arange(int(256 / per)) * per).astype(int) & 255; p = np.bincount(x, minlength=256) / x.size; g.append((e[I] @ p).max())
    out.update({"low byte of time alone, time known to 0.1 s and frames known (bits)": float(np.log2(int(256 / per))), "low byte of energy alone, time fully known: best guess (bits)": float(-np.log2(e.max())), "credited byte, time known to 0.1 s and frames known: best guess (bits)": float(-np.log2(np.mean(g)))})
    w = (L["pub"] // 600).astype(int); s = np.flatnonzero(np.bincount(w) > 3000); s = rng.choice(s, min(max(nfile // 10, 4), s.size), replace=False) if s.size else []
    T = [np.unique(L["t"][slice(*np.searchsorted(w, [i, i + 1]))]) for i in s]; T = [t[(t > np.median(t) - 330) & (t < np.median(t) + 330)] for t in T]
    if T:
        f0, pk = frame(T, 1e-4, 660.0, 200, 4900); R = [concentration(t[:: max(t.size // 1500, 1)], f0, 0.004) for t in T]
        out.update({"Meteosat: strongest frequency (Hz)": f0, "Meteosat: peak height over the median of the spectrum": pk, "Meteosat: times sit on frames, 0 to 1": float(np.median([r[0] for r in R]))})
    return out


# ------------------------------------------------------------------------------------------------ forecasts ahead
def runs():
    import netCDF4
    R = {}; o = box = None; note = []
    for d in range(-2, NDAY):
        day = D0 + timedelta(d); f = FORECAST_B / f"forecast_{day:%Y%m%d}00.nc"
        if not f.exists(): note.append(f"{day:%d %b}: no run"); continue
        with netCDF4.Dataset(f) as nc:
            la, lo = (np.ma.filled(nc[k][:], np.nan).astype(float) for k in ("lat", "lon")); v = nc["time"]; b = re.search(r"(\w+) since (\d{4}-\d\d-\d\d)[ T](\d\d:\d\d)", v.units)
            h = np.round(np.asarray(v[:], float) * {"hours": 1, "minutes": 1 / 60, "seconds": 1 / 3600}[b[1]] + (datetime.fromisoformat(f"{b[2]} {b[3]}+00:00") - day).total_seconds() / 3600).astype(int); a = np.nan_to_num(np.ma.filled(nc["lightning_total"][:], 0.0)).clip(0)
        box = box or (np.nanmin(lo), np.nanmax(lo), np.nanmin(la), np.nanmax(la)); R[d] = {int(x) - 1: a[k] for k, x in enumerate(h) if x >= 1}; o = (la, lo)      # key = first hour of the interval, from the run start
    return R, o, box, note


def auc(p, y):
    if y.all() or not y.any(): return None
    _, inv, c = np.unique(p, return_inverse=True, return_counts=True); r = (np.cumsum(c) - (c - 1) / 2)[inv]; k = y.sum(); return float((r[y].sum() - k * (k + 1) / 2) / (k * (y.size - k)))


def ahead(G, RR, l, n, it):
    R, (la, lo), box, _ = RR; H, K = NDAY * 24, 13; s = (G["lon"] >= box[0]) & (G["lon"] <= box[1]) & (G["lat"] >= box[2]) & (G["lat"] <= box[3]); c = cells({"lat": G["lat"][s], "lon": G["lon"][s]}, l); w = (G["t"][s] // 3600).astype(int)
    fc = cells({"lat": la.ravel(), "lon": lo.ravel()}, l); cl = np.unique(fc); fj = np.searchsorted(cl, fc); j = np.searchsorted(cl, c).clip(0, cl.size - 1); ok = (cl[j] == c) & (w >= 0) & (w < H); N = np.zeros((H, cl.size)); np.add.at(N, (w[ok], j[ok]), 1)
    cls = lambda x: np.minimum(np.floor(np.log2(np.maximum(x, 0.5))).astype(int) + 1, K - 1).clip(0); Y = cls(N); good = G["valid"].reshape(H, 6).all(1); hr = np.arange(H); day = hr // 24
    def near(A):
        M = A.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = cl + dy * 8192 + dx; k = np.searchsorted(cl, q).clip(0, cl.size - 1); M = np.maximum(M, np.where(cl[k] == q, A[..., k], 0))
        return M
    NY = near(Y); act = lambda ds: np.digitize((Y[good & np.isin(day, ds)] > 0).mean(0), [1e-9, .01, .03, .1, .2, .4]); res = {"degrees": 16 / 2 ** l, "cells": int(cl.size), "leads": {}}
    for L in LEADS:
        FC = np.zeros((H, cl.size)); have = np.zeros(H, bool)
        for v in hr:
            r = (v - L) // 24; k = v - 24 * r                                  # latest 00 UTC run started by the issue time
            if r in R and k in R[r]: FC[v] = np.bincount(fj, R[r][k].ravel(), cl.size); have[v] = True
        back = L + 1; ob, on = np.zeros_like(Y), np.zeros_like(Y); ob[back:], on[back:] = Y[:-back], NY[:-back]          # last full hour before the issue time
        lagd = 24 if L < 24 else 48; yes = np.zeros_like(Y); yes[lagd:] = Y[:-lagd]
        use = have & good; use[back:] &= good[:-back]; use[lagd:] &= good[:-lagd]; use[:max(back, lagd)] = False; f, fn = cls(np.ceil(FC)), near(cls(np.ceil(FC)))
        def ctx(ds):
            a = np.repeat(act(ds)[None], H, 0); h3 = np.repeat((hr % 24 // 3)[:, None], cl.size, 1)
            return [(0, (a,)), (0, (a, h3)), (1, (ob, a)), (1, (on, a)), (1, (yes, a)), (1, (ob, on)), (2, (f, a)), (2, (fn, a)), (2, (f, fn)), (2, (fn, on))]
        code = lambda C: sum(x.astype(np.int64) * 24 ** i for i, x in enumerate(C)); tr = [d for d in range(NTRAIN) if use[day == d].any()]; A, Bk = tr[::2], tr[1::2]; te = [d for d in range(NTRAIN, NDAY) if use[day == d].any()]
        if not Bk or not te: res["leads"][L] = {"note": "too few days"}; continue
        def rows(ds): t = np.flatnonzero(use & np.isin(day, ds)); return rng.choice(t, n), rng.integers(0, cl.size, n)
        def prob(ds, t, q):
            r = np.flatnonzero(use & np.isin(day, ds)); P = []
            for _, C in ctx(ds):
                z = code(C); T = np.bincount((z[r] * K + Y[r]).ravel(), minlength=576 * K).reshape(576, K) + 0.0; pool = T.sum(0) + 1 / K; T += pool / pool.sum(); P.append((T / T.sum(1, keepdims=True))[z[t, q]])
            return np.stack(P, 1)
        lab = np.array([x[0] for x in ctx(A)]); t, q = rows(Bk); PB = prob(A, t, q); e, qe = rows(te); PE = prob(tr, e, qe); y, ye = Y[t, q], Y[e, qe]; o = {}
        for at in (0, 1, 2):
            m = lab <= at; p = np.einsum("nck,c->nk", PE[:, m], em(PB[np.arange(n), :, y][:, m], it)); b = -np.log2(p[np.arange(n), ye]); D = day[e]
            o[f"C{at}"] = {"bits": float(np.median([b[D == d].mean() for d in te])), "days": [float(b[D == d].mean()) for d in te], "auc": [auc(1 - p[D == d, 0], ye[D == d] > 0) for d in te]}
        o["share_with_lightning"] = float((ye > 0).mean()); res["leads"][L] = o
    return res


# ------------------------------------------------------------------------------------------------ report
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--quick", action="store_true"); quick = ap.parse_args().quick
    C = dict(n=6000, g=60, it=60) if quick else dict(n=60_000, g=1500, it=200); J = {"quick": quick, "settings": C}; log("loading"); G, L = B.load_goes(), B.load_li()
    log("fixed spots"); TG, dropG, inG, iG = spots(G, L); TL, dropL, _, iL = spots(L, G); J["spots"] = {"GOES": dict(rule=iG, cells=TG), "Meteosat": dict(rule=iL, cells=TL)}; log(f"  GOES {iG}; Meteosat {iL}")
    tr = lambda g: np.unique(cells(g, 3)[g["pub"] < NTRAIN * 86400]); both = np.isin(cells(G, 3), np.intersect1d(tr(G), tr(L))); sc = (3, 5, 7, 8); J["positions"] = {}
    for name, g, s, o in (("GOES, full view, without the fixed spots", G, ~dropG, None), ("GOES, area seen by both satellites, without the fixed spots", G, both & ~dropG, L), ("Meteosat, full view, without the fixed spots", L, ~dropL, None)):
        if name.startswith("Meteosat") and not dropL.any(): log("  Meteosat: no cell left out, not repeated"); continue
        log(f"positions: {name}"); J["positions"][name] = B.Positions(g, s, o).run(C, sc, sc)
    log("shuffle across days"); p = rng.permutation(G["lat"].size); J["shuffle"] = B.Positions({"lat": G["lat"][p], "lon": G["lon"][p], "pub": G["pub"]}, np.ones(p.size, bool)).run(C, (3, 5, 8), (8,))
    if inG.sum() > 2000:
        log("credited byte inside the fixed spots"); v = ((G["raw_t"] ^ G["raw_e"]) & 255)[inG].astype(np.int64); day = (G["pub"][inG] // 86400).astype(int)
        J["byte_in_spots"] = B.scalar(v, G["pub"][inG], 8, C, True) if min((day < NTRAIN).sum(), (day >= NTRAIN).sum()) > 1000 else {}
    log("numerical share of time and energy"); J["numerical"] = numerical(L, 20 if quick else 200); log("forecasts ahead"); RR = runs(); J["ahead"] = {"notes": RR[3], "tables": [ahead(G, RR, l, C["n"], C["it"]) for l in (3, 5)] if RR[0] else []}
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"; R = DATA / "reports"; R.mkdir(parents=True, exist_ok=True)
    M = [f"# Sibila® Beacon pilot: follow-up checks {stamp}", "", "Status: " + ("QUICK TEST, NOT RESULTS" if quick else "COMPLETE"), "", "Definitions are in the script header. Training 27 Nov-3 Dec, scores 4-9 Dec 2026.", "", "## 1. Most active cells (0.125 degrees)"]
    pc = lambda x: "-" if x is None else f"{100 * x:.1f}%"
    for n, x in J["spots"].items():
        r = x["rule"]; M += ["", f"### {n}", "", f"Left out: {r['cells_left_out']} cells and their neighbours, {r['flashes_left_out']:,} flashes ({pc(r['share_left_out'])}). Rule, training days: more than {r['flashes_limit']:,.0f} flashes or {r['windows_limit']:.0f} active windows of 10 minutes.", "",
              "| Lat, lon (degrees) | Flashes | Share | Days (of 13) | Windows (of 1,872) | Hours of day with flashes | Busiest hour UTC (share) | Distinct positions | Median energy / all | Seen by the other satellite | By chance | Left out |", "|" + "---|" * 12]
        M += [f"| {c['lat']:.3f}, {c['lon']:.3f} | {c['flashes']:,} | {100 * c['share']:.2f}% | {c['days']} | {c['windows']} | {c['hours_active']} | {c['busiest_hour_utc']} ({pc(c['busiest_hour_share'])}) | {c['distinct_positions']:,} | {c['energy_ratio']:.2f} | {pc(c['matched'])} | {pc(c['by_chance'])} | {'yes' if c['left_out'] else 'no'} |" for c in x["cells"]]
    M += ["", "## 2. Position scores without the fixed spots"]
    for n, r in J["positions"].items(): M += ["", f"### {n}", "", *B.tab_pos(r)]
    M += ["", "## 3. Shuffle across days (GOES positions)", "", *B.tab_pos(J["shuffle"]), "", "## 4. Numerical share of time and energy", "", *[f"- {k.strip()}: {v:,.4g}" if isinstance(v, float) else f"- {k}: {v}" for k, v in J["numerical"].items()]]
    if J.get("byte_in_spots"): M += ["", "Credited byte of the flashes inside the fixed GOES spots:", *[f"- {a}: average {x['average']:.2f}, guess {x['guess']:.2f}, worst {x['worst']:.2f} bits" for a, x in J["byte_in_spots"].items()]]
    M += ["", "## 5. Lightning per cell and hour, 1 to 24 h ahead, north-western South America", "", f"Runs missing: {RR[3] or 'none'}. Values: median of the test days [lowest, highest].", "", "| Cell (degrees) | Lead (h) | Bits C0 | Bits C1 | Bits C2 | ROC area C0 | ROC area C1 | ROC area C2 | Cells and hours with lightning |", "|" + "---|" * 9]
    fm = lambda v, k: f"{np.median(v):.{k}f} [{min(v):.{k}f}, {max(v):.{k}f}]" if v else "-"
    for t in J["ahead"]["tables"]:
        for h, x in t["leads"].items(): M.append(f"| {t['degrees']:g} | {h} | {x['note']} | | | | | | |" if "note" in x else f"| {t['degrees']:g} | {h} | " + " | ".join(fm(x[c]["days"], 3) for c in ("C0", "C1", "C2")) + " | " + " | ".join(fm([v for v in x[c]["auc"] if v is not None], 2) for c in ("C0", "C1", "C2")) + f" | {pc(x['share_with_lightning'])} |")
    (R / f"pilot_followup_{stamp}.json").write_text(json.dumps(J, indent=1)); md = R / f"pilot_followup_{stamp}.md"; md.write_text("\n".join(M) + "\n")
    log(f"DONE: {md}")


if __name__ == "__main__": main()
