#!/usr/bin/env python3
"""Reproduce Appendix C verification checks from the frozen run logs and belief code:
1. Drifter-reuse and temporal-clustering sensitivity (Table C.1).
2. Single-factor sharing decomposition (B3-B2 vs. B4-B3) on Tier S, LASER, and Kuroshio.
3. Two-target Gaussian positive-detection reference-posterior validation (Table C.2).

Run from the repository root:
    PYTHONPATH=src python3 scripts/verify_appendix_c.py
"""
from __future__ import annotations

import collections
import datetime
import json
from pathlib import Path

import numpy as np

from sbsar.belief.detection import update_positive
from sbsar.belief.nested import NestedBelief, SegmentSweep

ROOT = Path(__file__).resolve().parents[1]


def cluster_boot(diffs, clusters, B=10000, seed=42):
    rng = np.random.default_rng(seed)
    c_map = collections.defaultdict(list)
    for d, c in zip(diffs, clusters):
        c_map[c].append(d)
    arrs = [np.array(c_map[k]) for k in sorted(c_map)]
    n_c = len(arrs)
    boots = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n_c, size=n_c)
        boots[b] = sum(arrs[i].sum() for i in idx) / sum(len(arrs[i]) for i in idx)
    return float(np.mean(diffs)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), n_c


def equal_cluster_boot(diffs, clusters, B=10000, seed=42):
    rng = np.random.default_rng(seed)
    c_map = collections.defaultdict(list)
    for d, c in zip(diffs, clusters):
        c_map[c].append(d)
    c_means = np.array([np.mean(v) for v in c_map.values()])
    n_c = len(c_means)
    idx = rng.integers(0, n_c, size=(B, n_c))
    boots = c_means[idx].mean(axis=1)
    return float(c_means.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), n_c


def check1_and_check3():
    print("=" * 72)
    print("CHECK 1 & CHECK 3: DRIFTER REUSE & SINGLE-FACTOR SHARING DECOMPOSITION")
    print("=" * 72)

    e1_setup = json.loads((ROOT / "results/e1/setup.json").read_text())
    episodes = {ep["index"]: ep for ep in e1_setup["episodes"]}
    e1_runs = [json.loads(l) for l in (ROOT / "results/e1/runs.jsonl").open()]

    def get_map(planner, belief):
        return {r["index"]: r["success_rate"] for r in e1_runs if r["planner"] == planner and r["belief"] == belief}

    # Connected components by shared drifter ID
    parent = {idx: idx for idx in episodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    d2e = collections.defaultdict(list)
    for idx, ep in episodes.items():
        for d in ep["ids"]:
            d2e[d].append(idx)
    for lst in d2e.values():
        for e in lst[1:]:
            ra, rb = find(lst[0]), find(e)
            if ra != rb:
                parent[ra] = rb

    m1, m2, m3, m4 = (get_map("anchor", b) for b in ("B1", "B2", "B3", "B4"))
    idx800 = sorted(set(m4) & set(m1))
    diff800 = np.array([m4[i] - m1[i] for i in idx800])
    day800 = [episodes[i]["day"] for i in idx800]
    dmin = min(datetime.date.fromisoformat(d) for d in day800)
    wk800 = [(datetime.date.fromisoformat(d) - dmin).days // 7 for d in day800]
    comp800 = [find(i) for i in idx800]

    print(f"LASER B4-B1 (N={len(idx800)}, unique drifters={len(d2e)}, components={len(set(comp800))}):")
    print("  Day blocks (weighted):   mean={:+.4f}, 95% CI=[{:+.4f}, {:+.4f}] (K={})".format(*cluster_boot(diff800, day800)))
    print("  Day blocks (equal wt):   mean={:+.4f}, 95% CI=[{:+.4f}, {:+.4f}] (K={})".format(*equal_cluster_boot(diff800, day800)))
    print("  7-day weekly blocks:     mean={:+.4f}, 95% CI=[{:+.4f}, {:+.4f}] (K={})".format(*cluster_boot(diff800, wk800)))
    print("  Drifter components:      mean={:+.4f}, 95% CI=[{:+.4f}, {:+.4f}] (K={})".format(*cluster_boot(diff800, comp800)))

    rng = np.random.default_rng(123)
    for label, idxs, ma, mb in [
        ("LASER B4-B1 (zero reuse)", idx800, m4, m1),
        ("LASER B4-B2 (zero reuse)", sorted(set(m4) & set(m2)), m4, m2),
        ("LASER B3-B2 (zero reuse)", sorted(set(m3) & set(m2)), m3, m2),
    ]:
        ms, los, his, ns = [], [], [], []
        for _ in range(100):
            used, chosen = set(), []
            for i in rng.permutation(idxs):
                ids = set(episodes[i]["ids"])
                if not (ids & used):
                    used |= ids
                    chosen.append(i)
            sub = np.array([ma[i] - mb[i] for i in chosen])
            ns.append(len(chosen))
            ms.append(sub.mean())
            bm = sub[rng.integers(0, len(sub), size=(2000, len(sub)))].mean(axis=1)
            los.append(np.percentile(bm, 2.5))
            his.append(np.percentile(bm, 97.5))
        print(f"  {label:26s}: mean N={np.mean(ns):.1f}, mean={np.mean(ms):+.4f}, median 95%=[{np.median(los):+.4f}, {np.median(his):+.4f}]")

    idx200 = sorted(set(m2) & set(m3) & set(m4))
    day200 = [episodes[i]["day"] for i in idx200]
    print(f"\nLASER 200-scenario single-factor decomposition (K={len(set(day200))} day blocks):")
    for lbl, ma, mb in [("B3-B2 (pure sharing)", m3, m2), ("B4-B3 (hier leeway)", m4, m3), ("B4-B2 (combined)", m4, m2)]:
        diff = np.array([ma[i] - mb[i] for i in idx200])
        print(f"  {lbl:22s}: mean={cluster_boot(diff, day200)[0]:+.4f}, 95% CI=[{cluster_boot(diff, day200)[1]:+.4f}, {cluster_boot(diff, day200)[2]:+.4f}]")

    # Kuroshio Extension
    ood_setup = json.loads((ROOT / "results/eood/setup.json").read_text())
    ood_eps = {ep["index"]: ep for ep in ood_setup["episodes"] if ep["basin"] == "kuroshio"}
    ood_runs = [json.loads(l) for l in (ROOT / "results/eood/runs.jsonl").open() if l.strip()]
    k_runs = [r for r in ood_runs if r["basin"] == "kuroshio"]
    by_b = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in k_runs:
        by_b[r["belief"]][r["index"]].append(r["success_rate"])
    k_idxs = sorted(ood_eps)
    k_days = [ood_eps[i]["day"] for i in k_idxs]
    # Kuroshio drifter-connected components
    kp = {i: i for i in k_idxs}
    def kfind(x):
        while kp[x] != x:
            kp[x] = kp[kp[x]]
            x = kp[x]
        return x
    kd2e = collections.defaultdict(list)
    for i in k_idxs:
        for d in ood_eps[i]["ids"]:
            kd2e[d].append(i)
    for lst in kd2e.values():
        for e in lst[1:]:
            ra, rb = kfind(lst[0]), kfind(e)
            if ra != rb:
                kp[ra] = rb
    k_comps = [kfind(i) for i in k_idxs]
    print(f"\nKuroshio Extension (N={len(k_idxs)} scenarios, 5 reps/scenario averaged, K_comp={len(set(k_comps))}):")
    for lbl, ba, bb in [("B4-B1", "B4", "B1"), ("B3-B2 (pure sharing)", "B3", "B2"), ("B4-B3 (hier leeway)", "B4", "B3")]:
        diff = np.array([np.mean(by_b[ba][i]) - np.mean(by_b[bb][i]) for i in k_idxs])
        m, lo, hi, K = cluster_boot(diff, k_days)
        print(f"  {lbl:22s}: mean={m:+.3f}, 95% day-block CI=[{lo:+.3f}, {hi:+.3f}] (K={K})")
        if lbl == "B4-B1":
            mc, loc, hic, Kc = cluster_boot(diff, k_comps)
            print(f"  {'B4-B1 (components)':22s}: mean={mc:+.3f}, 95% comp CI     =[{loc:+.3f}, {hic:+.3f}] (K={Kc})")

    # Tier S G=3 decomposition
    e2_runs = [json.loads(l) for l in (ROOT / "results/e2e3/runs.jsonl").open()]
    g3 = collections.defaultdict(dict)
    for r in e2_runs:
        if r["cell"] == "e2-G3-d12":
            g3[r["belief"]][(r["scenario"], r["rep"])] = r["success_rate"]
    common = sorted(set(g3["B2"]) & set(g3["B3"]) & set(g3["B4"]))
    t_days = [k[0].split("-")[1] for k in common]
    print(f"\nTier S G=3 (N={len(common)}, K_days={len(set(t_days))}):")
    for lbl, ba, bb in [("B3-B2 (pure sharing)", "B3", "B2"), ("B4-B3 (hier leeway)", "B4", "B3")]:
        diff = np.array([g3[ba][k] - g3[bb][k] for k in common])
        m, lo, hi, K = cluster_boot(diff, t_days)
        print(f"  {lbl:22s}: mean={m:+.4f}, 95% CI=[{lo:+.4f}, {hi:+.4f}] (K={K})")


def check2_refpost():
    print("\n" + "=" * 72)
    print("CHECK 2: TWO-TARGET GAUSSIAN POSITIVE-DETECTION REFERENCE POSTERIOR")
    print("=" * 72)
    r_s, p_d, sigma_y = 500.0, 0.85, 50.0
    R = sigma_y ** 2
    V_tot = 58.39e6
    CHI2_90 = 4.605170185988092
    uav_a, uav_b = np.array([2000.0, 0.0]), np.array([2600.0, 0.0])

    def q_foot(xy):
        sw = SegmentSweep(uav_a[None], uav_b[None], p_d, r_s)
        return -np.expm1(sw.log_miss(xy))

    def ref_no_miss(kappa, y1, ngrid=401):
        half = 6.0 * sigma_y
        xs = np.linspace(y1[0] - half, y1[0] + half, ngrid)
        ys = np.linspace(y1[1] - half, y1[1] + half, ngrid)
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)
        q = q_foot(pts)
        lp = -0.5 * (pts ** 2).sum(-1) / V_tot - 0.5 * ((pts - y1) ** 2).sum(-1) / R
        w = q * np.exp(lp - lp.max())
        w /= w.sum()
        mu1 = w @ pts
        d1 = pts - mu1
        cov1 = (d1 * w[:, None]).T @ d1
        cvar = V_tot * (1.0 - kappa ** 2)
        return kappa * mu1, cvar * np.eye(2) + (kappa ** 2) * cov1, pts, w, cvar

    rng_ref = np.random.default_rng(999)
    for name, kappa, y1 in [
        ("Strong (0.985), centre", 0.985, np.array([2300.0, 0.0])),
        ("Strong (0.985), edge", 0.985, np.array([2300.0, 0.90 * r_s])),
        ("Weak   (0.300), centre", 0.300, np.array([2300.0, 0.0])),
        ("Weak   (0.300), edge", 0.300, np.array([2300.0, 0.90 * r_s])),
    ]:
        mu2_ref, cov2_ref, pts, w, cvar = ref_no_miss(kappa, y1, ngrid=401)
        sd_ref = np.sqrt(0.5 * np.trace(cov2_ref))
        idx = rng_ref.choice(len(pts), size=5000, p=w)
        x2_ref = kappa * pts[idx] + rng_ref.normal(0.0, np.sqrt(cvar), (5000, 2))
        rng = np.random.default_rng(42)
        sig_s, sig_i = np.sqrt(kappa * V_tot), np.sqrt((1.0 - kappa) * V_tot)
        mu2s, sds, covs = [], [], []
        for _ in range(400):
            psi = rng.normal(0.0, sig_s, (64, 2))
            X = psi[:, None, None, :] + rng.normal(0.0, sig_i, (64, 2, 32, 2))
            b = NestedBelief.from_samples(X, Z=psi.copy(), S=None, store_paths=True)
            update_positive(b, g=0, y=y1, R=R, rng=rng, scheme="A", recompute=True, update_z=True)
            x2, w2, _ = b.particles(1)
            m2 = w2 @ x2
            d2 = x2 - m2
            c2 = (d2 * w2[:, None]).T @ d2
            mu2s.append(m2)
            sds.append(np.sqrt(0.5 * np.trace(c2)))
            inv_c = np.linalg.inv(c2 + 1e-6 * np.eye(2))
            dr = x2_ref - m2
            covs.append(np.mean(np.einsum("ni,ij,nj->n", dr, inv_c, dr) <= CHI2_90))
        bias = np.linalg.norm(np.mean(mu2s, axis=0) - mu2_ref)
        print(f"  {name:24s}: ref_sd={sd_ref:6.1f} m | |bias|={bias:5.1f} m ({100*bias/sd_ref:.2f}%) | width={np.mean(sds)/sd_ref:.3f} | 90%_mass={100*np.mean(covs):.1f}%")

    # Row 5: Strong sharing (0.985), edge + prior historical miss sweep
    kappa = 0.985
    y1 = np.array([2300.0, 0.90 * r_s])
    miss_sw = SegmentSweep(np.array([[2300.0, -500.0]]), np.array([[2300.0, 2500.0]]), p_d, r_s)
    rng_is = np.random.default_rng(202)
    x1 = y1 + rng_is.normal(0.0, sigma_y, (1_000_000, 2))
    qh = q_foot(x1)
    psi_sd = np.sqrt(kappa * (1.0 - kappa) * V_tot)
    sig_s, sig_i = np.sqrt(kappa * V_tot), np.sqrt((1.0 - kappa) * V_tot)
    psi = kappa * x1 + rng_is.normal(0.0, psi_sd, (1_000_000, 2))
    x2_all = psi + rng_is.normal(0.0, sig_i, (1_000_000, 2))
    lw = -0.5 * (x1 ** 2).sum(-1) / V_tot + miss_sw.log_miss(x1) + miss_sw.log_miss(x2_all)
    w_all = qh * np.exp(lw - lw.max())
    w_all /= w_all.sum()
    mu2_ref = w_all @ x2_all
    d2_ref = x2_all - mu2_ref
    cov2_ref = (d2_ref * w_all[:, None]).T @ d2_ref
    sd_ref = np.sqrt(0.5 * np.trace(cov2_ref))
    x2_ref = x2_all[rng_ref.choice(len(x2_all), size=5000, p=w_all)]
    rng = np.random.default_rng(42)
    mu2s, sds, covs = [], [], []
    for _ in range(400):
        psi_f = rng.normal(0.0, sig_s, (64, 2))
        X = psi_f[:, None, None, :] + rng.normal(0.0, sig_i, (64, 2, 32, 2))
        b = NestedBelief.from_samples(X, Z=psi_f.copy(), S=None, store_paths=True)
        b.update_negative(miss_sw)
        update_positive(b, g=0, y=y1, R=R, rng=rng, scheme="A", recompute=True, update_z=True)
        x2, w2, _ = b.particles(1)
        m2 = w2 @ x2
        d2 = x2 - m2
        c2 = (d2 * w2[:, None]).T @ d2
        mu2s.append(m2)
        sds.append(np.sqrt(0.5 * np.trace(c2)))
        inv_c = np.linalg.inv(c2 + 1e-6 * np.eye(2))
        dr = x2_ref - m2
        covs.append(np.mean(np.einsum("ni,ij,nj->n", dr, inv_c, dr) <= CHI2_90))
    bias = np.linalg.norm(np.mean(mu2s, axis=0) - mu2_ref)
    print(f"  {'Strong, edge+prior miss':24s}: ref_sd={sd_ref:6.1f} m | |bias|={bias:5.1f} m ({100*bias/sd_ref:.2f}%) | width={np.mean(sds)/sd_ref:.3f} | 90%_mass={100*np.mean(covs):.1f}%")


if __name__ == "__main__":
    check1_and_check3()
    check2_refpost()
