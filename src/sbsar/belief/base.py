"""Belief interface used by SPBSearchEnv (01 sec 7).

A belief is called by the environment at fixed points of every control step, in this order:
  propagate(env)                      after the true targets have moved, before env.t advances
  update(env, start, end, confirmed)  after sensing; env.found already includes this step's detections
  pvf_particles(env, g)               whenever the physics value field is computed
`confirmed` maps each newly found target id to its confirmed position (m). A belief may use only env.cfg,
env.flow, env.t, env.found, env.coverage_update_enabled and env.belief_rng; never env.targets or env.world_rng.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Belief(Protocol):
    name: str

    def reset(self, env) -> None: ...

    def propagate(self, env) -> None: ...

    def update(self, env, start: np.ndarray, end: np.ndarray, confirmed: dict) -> None: ...

    def pvf_particles(self, env, g: int) -> tuple[np.ndarray, np.ndarray]:
        """Positions (P, 2) in m and the weights the value field uses (intensity mode: unnormalised mass)."""
        ...