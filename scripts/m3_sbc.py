"""M3b: simulation-based calibration on Tier S, as registered in 01 sec 8.4 (2026-10-26).

Truth = belief prior = IncidentModel() defaults; dev scenarios (anchor train + validation), delay 6 h; data collected
by the network-free anchor reading the belief under test; stop at step 120 or when all targets are found.
Writes results/m3/sbc_episodes.jsonl and results/m3/sbc_summary.json."""
import json
import os
import pathlib
import sys
import time
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")
import numpy as np  # noqa: E402

L, DELAY, SEED0 = 99, 6 * 3600.0, 930000
T_STOP = int(os.environ.get("M3_TSTOP", "120"))  # registered: 120; v3-early power arm: 40 (01 sec 8.4)
PLAN = [("B3", "shared", 400), ("B2", "independent", 200), ("B0", "fixed", 200), ("B5", "oracle", 200)]
# Diagnostics only (not the registered run): M3_PLAN='[["B3","shared",120]]', M3_BELIEF_KW='{"M":64,"N":32}'.
PLAN = [tuple(p) for p in json.loads(os.environ.get("M3_PLAN", json.dumps(PLAN)))]
BELIEF_KW = json.loads(os.environ.get("M3_BELIEF_KW", "{}"))
CRITERIA = dict(chi2_p_holm_min=0.05, cover_tol=0.05, ess_frac_min=0.2, ess_share_min=0.90, cover90_after_min=0.80)
CHI2_90_2D = 4.605170185988092
_data = None


def data():
    global _data
    if _data is None:
        from sbsar import tier_s
        pool, wind, rows = tier_s.load()
        _data = (pool, wind, [r for r in rows if r["split"] in ("train", "validation")])
    return _data


def ranks(samples, weights, truth, rng):
    s = samples[rng.choice(len(weights), size=L, p=weights / weights.sum())]
    less, eq = (s < truth).sum(0), (s == truth).sum(0)
    return less + rng.integers(0, eq + 1)


def run(job):
    import torch
    from sbsar import tier_s
    from sbsar.belief.spb import IncidentModel, NestedPF
    from sbsar.policies import make_planner
    torch.set_num_threads(1)
    label, mode, rep = job
    pool, wind, rows = data()
    row, seed = rows[rep % len(rows)], SEED0 + rep
    belief = NestedPF(mode, IncidentModel(), **(BELIEF_KW if mode in ("shared", "independent") else {}))
    env = tier_s.make_env(pool, wind, row, DELAY, belief)
    obs, info = env.reset(seed)
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    rng = np.random.default_rng([seed, 77])
    first, steps = None, 0
    while not env.done and steps < T_STOP:
        before = int(env.found.sum())
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
        steps += 1
        if first is None and env.found.sum() > before and not env.found.all():
            rem = np.flatnonzero(~env.found)
            cover = []
            for g in rem:
                x, w = belief.position_samples(g)
                m = w @ x
                d = x - m
                e = env.targets[g] - m
                cover.append(bool(e @ np.linalg.solve((w[:, None] * d).T @ d, e) <= CHI2_90_2D))
            ess = [belief.groups[belief.where[g][0]][0].outer_ess() / belief.M for g in rem] if mode in ("shared", "independent") else [1.0]
            first = dict(step=steps, ess_frac=float(min(ess)), cover90=cover)
    out = dict(label=label, mode=mode, rep=rep, scenario=row["id"], seed=seed, steps=steps, found=int(env.found.sum()),
               outside_at_start=info["outside_at_start"], first=first, pos=[], psi=None)
    for g in np.flatnonzero(~env.found):
        x, w = belief.position_samples(g)
        out["pos"].append(ranks(x, w, env.targets[g], rng).tolist())
    if mode in ("shared", "independent"):
        psi = env.oracle_psi()
        truth = np.r_[psi["b_now"], psi["lam_class"], psi["phi"]]
        rem = np.flatnonzero(~env.found)
        Z, W = belief.psi_samples(int(rem[0]) if len(rem) else 0)
        out["psi"] = ranks(Z, W, truth, rng).tolist()
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def summarize(rows):
    from scipy.stats import chisquare
    q = {}
    pos = np.array([r for x in rows for r in x["pos"]], dtype=int).reshape(-1, 2)
    q["pos_x"], q["pos_y"] = pos[:, 0], pos[:, 1]
    psi = [x["psi"] for x in rows if x["psi"] is not None]
    if psi:
        psi = np.array(psi, dtype=int)
        for j, k in enumerate(("b_x", "b_y", "lambda", "phi")):
            q[k] = psi[:, j]
    res = {}
    for k, r in q.items():
        h = np.bincount(np.minimum(r // 10, 9), minlength=10)
        res[k] = dict(n=int(len(r)), hist=h.tolist(), chi2_p=float(chisquare(h).pvalue),
                      cover50=float(np.mean((r >= 25) & (r <= 74))), cover90=float(np.mean((r >= 5) & (r <= 94))))
    adj = holm([v["chi2_p"] for v in res.values()])
    for (k, v), a in zip(res.items(), adj):
        v["chi2_p_holm"] = float(a)
    f = [x["first"] for x in rows if x["first"]]
    after = dict(n=len(f), ess_share=float(np.mean([y["ess_frac"] > CRITERIA["ess_frac_min"] for y in f])) if f else None,
                 cover90=float(np.mean([c for y in f for c in y["cover90"]])) if f else None)
    ok = all(v["chi2_p_holm"] > CRITERIA["chi2_p_holm_min"] and abs(v["cover50"] - .5) <= CRITERIA["cover_tol"]
             and abs(v["cover90"] - .9) <= CRITERIA["cover_tol"] for v in res.values())
    if f:
        ok = ok and after["ess_share"] >= CRITERIA["ess_share_min"] and after["cover90"] >= CRITERIA["cover90_after_min"]
    return dict(episodes=len(rows), quantities=res, after_first_detection=after, passes=bool(ok),
                found_mean=float(np.mean([x["found"] for x in rows])), outside_mean=float(np.mean([x["outside_at_start"] for x in rows])))


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(lab, mode, rep) for lab, mode, n in PLAN for rep in range(n)]
    out_dir = ROOT / "results/m3" / os.environ.get("M3_TAG", "v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(int(os.environ.get("M3_PROCS", "3"))) as p, open(out_dir / "sbc_episodes.jsonl", "w") as fh:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.append(r)
    summary = dict(criteria=CRITERIA, plan=PLAN, belief_kw=BELIEF_KW, L=L, t_stop=T_STOP, delay_s=DELAY,
                   runtime_s=round(time.time() - t0, 1),
                   beliefs={lab: summarize([r for r in rows if r["label"] == lab]) for lab, _, _ in PLAN})
    (out_dir / "sbc_summary.json").write_text(json.dumps(summary, indent=2))
    for lab, s in summary["beliefs"].items():
        print(lab, "passes" if s["passes"] else "FAILS", json.dumps(s["after_first_detection"]),
              {k: (round(v["chi2_p_holm"], 3), round(v["cover50"], 3), round(v["cover90"], 3)) for k, v in s["quantities"].items()})
