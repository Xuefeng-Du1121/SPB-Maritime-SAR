"""E7: a Tier S training pool with the interface train_formal_mappo expects from OceanTrainingPool (02 sec 6.5).

Each reset draws a training-split scenario exactly as OceanTrainingPool does (SeedSequence([seed, 991206])) and runs
one Tier S episode there: incident at the scenario time and origin, search after delay_s, structured drift error from
`truth`, belief `belief_factory()` (B0 or B4). One TierSEnv per scenario is built on first use and reused; every
attribute the trainer touches (cfg, step, state, exchange_messages, uavs, found, t, ...) is that of the current env."""
from __future__ import annotations

import numpy as np

from . import tier_s
from .belief.spb import IncidentModel


class TierSTrainingPool:
    def __init__(self, belief_factory, delay_s=12 * 3600.0, truth=IncidentModel()):
        pool, wind, rows = tier_s.load()
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_wind", wind)
        object.__setattr__(self, "_rows", [r for r in rows if r["split"] == "train"])
        object.__setattr__(self, "_make_belief", belief_factory)
        object.__setattr__(self, "_delay", float(delay_s))
        object.__setattr__(self, "_truth", truth)
        object.__setattr__(self, "_envs", {})
        object.__setattr__(self, "_vd", False)
        object.__setattr__(self, "active_scenario_id", self._rows[0]["id"])
        object.__setattr__(self, "_cur", self._env(self._rows[0]))
        if not self._rows:
            raise ValueError("no training scenarios")

    def _env(self, row):
        if row["id"] not in self._envs:
            e = tier_s.TierSEnv(self._pool.field, self._wind, row["origin_lonlat"], row["start_utc"], self._delay,
                                self._pool.cfg, truth=self._truth, belief=self._make_belief())
            e.value_density_enabled = self._vd
            self._envs[row["id"]] = e
        return self._envs[row["id"]]

    def reset(self, seed=0):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 991206]))
        row = self._rows[int(rng.integers(len(self._rows)))]
        object.__setattr__(self, "active_scenario_id", row["id"])
        object.__setattr__(self, "_cur", self._env(row))
        return self._cur.reset(seed)

    def reset_for_training_scenario(self, seed, scenario_id):
        row = next(r for r in self._rows if r["id"] == scenario_id)
        object.__setattr__(self, "active_scenario_id", row["id"])
        object.__setattr__(self, "_cur", self._env(row))
        return self._cur.reset(seed)

    def forcing_metadata(self):
        meta = self._cur.forcing_metadata()
        meta.update(tier="S", delay_s=self._delay, truth=repr(self._truth), belief=self._cur.belief.name,
                    allowed_split="train", training_scenario_ids=[r["id"] for r in self._rows])
        return meta

    def close(self):
        pass  # the forcing field is shared by every env of the pool

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_cur"), name)

    def __setattr__(self, name, value):
        if name == "value_density_enabled":
            object.__setattr__(self, "_vd", value)
            for e in self._envs.values():
                e.value_density_enabled = value
        else:
            setattr(self._cur, name, value)
