"""Exploratory (not registered): why B4 < B3 under PVF-greedy in E1 (02 sec 6.5, E1 interpretation item 2).
Reruns the first N E1 episodes with B3 and B4 under PVF-greedy and records, at the start of the search, the spread
of each target cloud, the concentration of the value field (max cell / total) and the distance from the first
PVF-greedy goal of each UAV to the nearest true target. Truth is used only for this diagnosis."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

import e1_laser as E  # noqa: E402

N = 20

if __name__ == "__main__":
    import torch
    from sbsar.policies import make_planner
    from sbsar.tier_r import TierREnv
    torch.set_num_threads(1)
    setup = json.loads((ROOT / "results/e1/setup.json").read_text())
    model_kw = setup["model"]
    cl = E.select_clusters()[:N]
    f = E.fields("laser")
    eps = E.build(cl, E.read_laser(sorted({i for c in cl for i in c["ids"]})), f["cur"], model_kw["sigma0_m"])
    e1 = {(r["index"], r["belief"]): r for r in map(json.loads, open(ROOT / "results/e1/runs.jsonl"))
          if r["planner"] == "pvf-greedy" and r["index"] < N}
    rows = []
    for ep in eps:
        for lab in ("B3", "B4"):
            env = TierREnv(f["cur"], f["wind"], ep, f["cfg"], belief=E.make_belief(lab, model_kw),
                           alt_currents=[(f["glorys"], f["shift"])])
            obs, _ = env.reset(E.EVAL_SEED + ep["index"])
            spread = [float(np.sqrt(np.trace(np.cov(env.belief.position_samples(g)[0].T, aweights=env.belief.position_samples(g)[1])))) for g in range(3)]
            v = np.asarray(obs["value_density"])
            pts, pos = np.asarray(obs["prior_grid_m"]), np.asarray(obs["positions_m"])
            goal = pts[np.argmax(v[None] / (1 + np.linalg.norm(pts[None] - pos[:, None], axis=-1) / 5000.0), axis=1)]
            tgt = env.targets
            d_goal = float(np.mean(np.min(np.linalg.norm(goal[:, None] - tgt[None], axis=-1), axis=1)))
            pl = make_planner("pvf-greedy", env.cfg)
            pl.reset(obs)
            while not env.done:
                obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
            rows.append(dict(index=ep["index"], belief=lab, spread_km=float(np.mean(spread)) / 1000, pvf_max_frac=float(v.max() / v.sum()),
                             goal_to_target_km=d_goal / 1000, success=info["success_rate"],
                             matches_e1=info["success_rate"] == e1[(ep["index"], lab)]["success_rate"]))
            print(json.dumps(rows[-1]), flush=True)
    out = {lab: {k: float(np.mean([r[k] for r in rows if r["belief"] == lab])) for k in ("spread_km", "pvf_max_frac", "goal_to_target_km", "success")}
           for lab in ("B3", "B4")}
    out["reproduces_e1"] = all(r["matches_e1"] for r in rows)
    (ROOT / "results/e1/explore_pvf_b3b4.json").write_text(json.dumps(dict(summary=out, rows=rows), indent=1))
    print(json.dumps(out, indent=1))
