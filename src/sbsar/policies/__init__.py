"""Planners that consume the belief through the public value field (02 sec 6.3)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from peva_sim.formal_mappo import features, physics_anchor_term
from peva_sim.ppo_math import disk_action

from .param_planners import ParamGreedy
from .paper_planners import EXTRA
from .relocating import RelocatingExpandingSquare, RelocatingSectorSearch


class AnchorOnly:
    """Network-free physics anchor, exactly as tools/eval_misspec.py --physics-only (alpha 4, K peaks)."""
    name = "anchor"

    def __init__(self, cfg, angle_deg=30.0, alpha=4.0, peaks=3):
        self.cfg, self.angle, self.alpha, self.K = replace(cfg, n_targets=peaks), angle_deg, alpha, peaks

    def reset(self, obs):
        pass

    def act(self, obs, cfg, state=None):
        x = torch.as_tensor(features(obs, self.cfg, True, True), dtype=torch.float32)
        return disk_action(physics_anchor_term(x, cfg.n_uavs, self.K, self.angle, self.alpha), cfg.speed_mps).numpy()


RELOCATING = {c.name: c for c in (RelocatingSectorSearch, RelocatingExpandingSquare)}


def make_planner(name, cfg):
    """Same settings as the anchor paper's evaluator: travel scale 5 km, exclusion max(1.5 r_s, cell size)."""
    if name == "anchor":
        return AnchorOnly(cfg, peaks=cfg.n_targets)  # K = number of targets (3 in the anchor paper)
    if name == "pvf-greedy":
        return ParamGreedy(5000.0, max(1.5 * cfg.sensing_m, cfg.region_m / cfg.grid_side))
    if name in RELOCATING:
        return RELOCATING[name]()
    if name in EXTRA:
        return EXTRA[name]()
    from peva_sim.classical_policies import make_policy
    return make_policy(name)


def needs_confirmations(name):
    return name in RELOCATING