"""E7 evaluation on LASER (configs/e7_frozen_plan.json): residual checkpoints x eval beliefs on the first 100 E1
confirmatory episodes, deterministic mean action and learned CommNet messages as tools/eval_misspec.py.
usage: e7_eval.py --stage A|B [--dry]   writes results/e7/eval-<stage>.jsonl (appends; finished rows are skipped)."""
import argparse
import hashlib
import json
import os
import pathlib
import sys
from dataclasses import replace
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")
import numpy as np  # noqa: E402

import e1_laser as E  # noqa: E402

PLAN = json.loads((ROOT / "configs/e7_frozen_plan.json").read_text())
PR = pathlib.Path("/home/ubuntu-a/data/peva-phys-residual")
_M = {}


def checkpoints(stage):
    if stage == "A":
        cm = json.loads((PR / "runs/complete-paper-v3/ckpt-map.json").read_text())["anchor-ang30"]
        return [(f"A-anchor-seed{s}", "paper", int(s), row["checkpoint"]) for s, row in sorted(cm.items(), key=lambda kv: int(kv[0]))]
    out = []
    for tb in PLAN["train_beliefs"]:
        for s in PLAN["seeds"]:
            p = ROOT / f"runs/e7/train-{tb}-seed{s}/checkpoint.pt"
            if p.exists() and ((p.parent / "DONE").exists() or os.environ.get("E7_ALLOW_UNFINISHED") == "1"):
                out.append((f"B-{tb}-seed{s}", tb, s, str(p)))
    return out


def model_of(path, cfg):
    if path not in _M:
        import torch
        from peva_sim.formal_mappo import FormalMAPPO
        saved = torch.load(path, map_location="cpu", weights_only=False)
        meta, sd = saved["metadata"], saved["model"]
        want = cfg_dict(cfg)
        diff = {k: (meta["config"].get(k), v) for k, v in want.items() if meta["config"].get(k) != v}
        if diff:
            raise ValueError(f"checkpoint config differs from the E1 config {diff}: {path}")
        lc = "actor.message_head.weight" in sd
        obs_dim = sd["actor.message_head.weight"].shape[1] if lc else sd["actor.encoder.0.weight"].shape[1]
        a = meta["args"]
        m = FormalMAPPO(obs_dim, sd["critic.0.weight"].shape[1], sd["actor.encoder.0.weight"].shape[0], learned_comm=lc,
                        role_dim=cfg.n_uavs, critic_mode="centralized", communication_type="commnet" if lc else "none",
                        anchor_strength=float(a["pvf_anchor_strength"]), anchor_angle_deg=float(a["pvf_anchor_angle_deg"]),
                        anchor_targets=cfg.n_targets)
        m.load_state_dict(sd)
        m.eval()
        _M[path] = (m, lc, float(a["pvf_anchor_strength"]) > 0, bool(a["pvf"]))
    return _M[path]


def cfg_dict(cfg):
    from dataclasses import asdict
    return asdict(cfg)


def run(job):
    import torch
    from peva_sim.formal_mappo import exchange_actor_messages, features
    from peva_sim.ppo_math import disk_action
    from sbsar.tier_r import TierREnv
    torch.set_num_threads(1)
    tag, train_b, seed, path, ep, eval_b, model_kw = job
    f = E.fields("laser")
    cfg = f["cfg"]
    model, lc, anchored, use_pvf = model_of(path, cfg)
    belief = E.make_belief(eval_b, model_kw)
    env = TierREnv(f["cur"], f["wind"], ep, cfg, belief=belief, alt_currents=[(f["glorys"], f["shift"])])
    env.value_density_enabled = use_pvf
    obs, info = env.reset(E.EVAL_SEED + ep["index"])
    hidden = model.actor.initial_state(cfg.n_uavs)
    mask = torch.zeros(cfg.n_uavs, 1)
    while not env.done:
        with torch.no_grad():
            x = torch.as_tensor(features(obs, cfg, use_pvf, anchored), dtype=torch.float32)
            cm = exchange_actor_messages(model.actor, x, env)[0] if lc else None
            mean, _, hidden = model.actor.step(x, hidden, mask, cm)
            action = disk_action(mean, cfg.speed_mps).numpy()
        obs, _, _, _, info = env.step(action)
        mask.fill_(1.0)
    return dict(tag=tag, stage=tag[0], train_belief=train_b, seed=seed, eval_belief=eval_b, index=ep["index"],
                day=ep["day"], comp=ep["comp"], success_rate=info["success_rate"], ttd_all=info["ttd_all"],
                all_found=bool(env.found.all()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("A", "B"))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    model_kw = json.loads((ROOT / "results/e1/setup.json").read_text())["model"]
    E.fields("laser")
    cl = E.select_clusters()[:2 if a.dry else 100]
    eps = E.build(cl, E.read_laser(sorted({i for c in cl for i in c["ids"]})), E.fields("laser")["cur"], model_kw["sigma0_m"])
    cks = checkpoints(a.stage)[:1 if a.dry else None]
    evb = PLAN["stage_A"]["eval_beliefs"] if a.stage == "A" else ["B0", "B4"]
    out = ROOT / "results/e7" / (f"eval-{a.stage}-dry.jsonl" if a.dry else f"eval-{a.stage}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["tag"], r["eval_belief"], r["index"]) for r in map(json.loads, open(out))}
    jobs = [(t, tb, s, p, e, b, model_kw) for t, tb, s, p in cks for b in evb for e in eps if (t, b, e["index"]) not in done]
    print("checkpoints", len(cks), "jobs", len(jobs), flush=True)
    with Pool(int(os.environ.get("E7_PROCS", "4"))) as pool, open(out, "a") as fh:
        for x in pool.imap_unordered(run, jobs, chunksize=1):
            fh.write(json.dumps(x) + "\n")
            fh.flush()
            if a.dry:
                print(x, flush=True)
