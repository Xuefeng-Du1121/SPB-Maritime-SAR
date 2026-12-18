"""B0: the anchor paper's particle filter (anchor paper eqs. 4-5), moved out of MaritimeSAR.step unchanged.

The state stays in env.particles / env.weights, created by MaritimeSAR.reset from env.belief_rng, so the random
stream is consumed in the original order and upstream readers of these arrays keep working."""
from __future__ import annotations

import numpy as np

from peva_sim.env import reflect, segment_distance


class LegacyPF:
    name = "B0-legacy"

    def reset(self, env):
        pass

    def propagate(self, env):
        c = env.cfg
        scale = np.sqrt(2 * c.diffusion_m2s * c.dt_s)
        env.particles = reflect(env.particles + env.flow(env.particles, env.t) * c.dt_s
                                + env.belief_rng.normal(0, scale, env.particles.shape), c.region_m)

    def update(self, env, start, end, confirmed):
        c = env.cfg
        for g in range(c.n_targets):
            if env.found[g]:
                env.weights[g].fill(0)
            elif env.coverage_update_enabled:
                d = segment_distance(env.particles[g], start, end)
                miss = np.prod(1 - c.detection_p * np.maximum(0, 1 - (d / c.sensing_m) ** 2), axis=1)
                w = env.weights[g] * miss
                total = w.sum()
                if c.coverage_mode == "intensity":
                    env.weights[g] = w
                else:
                    env.weights[g] = w / total if total > 1e-300 else np.full(c.particles, 1 / c.particles)

    def pvf_particles(self, env, g):
        return env.particles[g], env.weights[g]