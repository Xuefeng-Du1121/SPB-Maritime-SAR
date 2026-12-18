"""One full Tier S episode per belief (anchor planner, test-jan22, 6-h delay): wall time and outcome."""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from sbsar import tier_s  # noqa: E402
from sbsar.belief.spb import IncidentModel, NestedPF  # noqa: E402
from sbsar.policies import make_planner  # noqa: E402

torch.set_num_threads(1)
pool, wind, rows = tier_s.load("test")
for mode in ("fixed", "independent", "shared", "oracle"):
    env = tier_s.make_env(pool, wind, rows[0], 6 * 3600.0, NestedPF(mode, IncidentModel()))
    t0 = time.time()
    obs, info = env.reset(7)
    t_reset = time.time() - t0
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
    out = dict(reset_s=round(t_reset, 1), total_s=round(time.time() - t0, 1), steps=int(env.t / env.cfg.dt_s),
               success=info["success_rate"], ttd=round(info["ttd_all"], 3), outside=info["outside_at_start"],
               land=env.current.n_land, clamped=env.current.n_clamped, **env.belief.diagnostics())
    print(mode, json.dumps(out), flush=True)
