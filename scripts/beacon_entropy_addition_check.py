#!/usr/bin/env python3 python3
"""
Sibila® Beacon - exact numerical check of the entropy-addition propositions on small dependent sources.
Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Every sequence is enumerated, so nothing is sampled. Usage: beacon_entropy_addition_check.py
"""
import itertools, sys
import numpy as np
if "--help" in sys.argv: print(__doc__); sys.exit()
rng = np.random.default_rng(29122026)


def tree(K, n, conc):
    """a random law of full memory: one distribution per history"""
    return [rng.dirichlet(np.full(K, conc), size=K ** i) for i in range(n)]


def joint(T):
    p = np.ones(1)
    for t in T: p = (p[:, None] * t).ravel()
    return p


def smooth_hmin(P, eps):
    """largest k with sum (P - 2^-k)+ <= eps"""
    p = np.sort(P)[::-1]; c = np.cumsum(p); j = np.arange(1, p.size + 1); lev = (c - eps) / j; nxt = np.append(p[1:], 0)
    i = np.argmax(lev >= nxt); return -np.log2(max(lev[i], 1e-300))


def one(K, n, lam, eps, conc, mix):
    TP, TR = tree(K, n, conc), tree(K, n, 1.0); TQ = [(1 - mix) * a + mix * b for a, b in zip(TP, TR)]; P, Q = joint(TP), joint(TQ)
    S = np.zeros(1); A = np.zeros(1); low = np.zeros(1, bool)
    for t, q in zip(TP, TQ):
        v = (t * q ** lam).sum(1); A = np.repeat(A - np.log2(v) / lam, K); S = (S[:, None] - np.log2(q)).ravel(); low = np.repeat(low, K) | (S <= A - np.log2(1 / eps) / lam)
    ville = P[low].sum(); k = A.min() - np.log2(1 / eps) / lam; e = P[S < k].sum(); r = np.log2(P / Q); d = max(np.quantile(r, .999), 0); eta = P[r > d].sum()
    return ville / eps, (k - d) - smooth_hmin(P, min(eps + eta, .999)), e / eps


worst = np.full(3, -np.inf); N = 0
for K, n in ((2, 10), (3, 7), (4, 6)):
    for lam, eps, conc, mix in itertools.product((.25, .5, 1), (2**-3, 2**-6, 2**-10), (.1, .5, 3), (0, .05, .5)):
        for _ in range(12): worst = np.maximum(worst, one(K, n, lam, eps, conc, mix)); N += 1
print(f"{N} random sources with full memory")
print(f"Prop. 2: largest exceedance probability / eps = {worst[0]:.3f} (must be <= 1)")
print(f"Prop. 1 with 2: largest (claimed bits - exact smooth min-entropy) = {worst[2-1]:.3f} (must be <= 0)")
K, n = 4, 8; stay = .9; M = np.full((K, K), (1 - stay) / 3); np.fill_diagonal(M, stay); T = [np.full((1, K), 1 / K)] + [np.tile(M, (K ** (i - 1), 1)) for i in range(1, n)]; P = joint(T)
print(f"Persistent source (stays in its state with probability {stay}, {n} steps): bits added as if independent = {n * np.log2(K):.1f}; exact min-entropy = {-np.log2(P.max()):.2f}; sum of conditional min-entropies = {np.log2(K) - (n - 1) * np.log2(stay):.2f}")
bad = (worst[0] > 1 + 1e-9) or (worst[1] > 1e-9); print("FAILED" if bad else "ALL PASS"); sys.exit(int(bad))
