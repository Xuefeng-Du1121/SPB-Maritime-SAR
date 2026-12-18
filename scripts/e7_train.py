"""E7 stage B: train the anchor paper's physics residual (train_formal_mappo, unchanged) on Tier S with an SPB belief.

usage: e7_train.py --belief B0|B4 --seed S [--device cpu|cuda] [--updates 800] [--out runs/e7/...]
The trainer's environment is replaced by sbsar.train_pool.TierSTrainingPool; every PPO setting is the anchor
paper's anchor-ang30 run (pvf, anchor strength 4, angle 30, 800 updates x 256, commnet)."""
import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")

PLAN = json.loads((ROOT / "configs/e7_frozen_plan.json").read_text())


def factory(label):
    from sbsar.belief.spb import IncidentModel, NestedPF
    spec = dict(PLAN["train_beliefs"][label])
    mode = spec.pop("mode")
    nu = spec.pop("sigma_nu", 0.0)
    return lambda: NestedPF(mode, IncidentModel(sigma_nu=nu), name=label, **spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--belief", required=True, choices=sorted(PLAN["train_beliefs"]))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--updates", type=int, default=PLAN["ppo"]["updates"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import peva_sim.train_formal_mappo as T
    from sbsar.train_pool import TierSTrainingPool
    T.OceanTrainingPool = lambda inventory_path: TierSTrainingPool(factory(a.belief), PLAN["delay_h"] * 3600.0)
    p = PLAN["ppo"]
    out = a.out or f"runs/e7/train-{a.belief}-seed{a.seed}"
    T.main(["--updates", str(a.updates), "--rollout", str(p["rollout"]), "--seed", str(a.seed), "--pvf",
            "--pvf-anchor-strength", str(p["anchor_strength"]), "--pvf-anchor-angle-deg", str(p["anchor_angle_deg"]),
            "--inventory", "configs/formal-ocean-forcing-inventory-v1.json", "--device", a.device, "--out", out])
    (ROOT / out / "DONE").write_text("ok\n")  # stage-B evaluation only reads finished runs
