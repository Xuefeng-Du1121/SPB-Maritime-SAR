"""B6: backward-integration relocation (01 sec 3; the thesis chapter-5 approach), on top of the fixed model B1.

Until the first confirmed detection it is the fixed-model belief. At the first detection of target g* at y (time t):
  1. backward cloud: n_flat particles start at y + N(0, R) and are integrated with -v (forecast current, prior-mean
     leeway, b = 0) and diffusion sqrt(2 D dt) back to the incident time -delay: samples of x0 of g*;
  2. every remaining target is reseeded as backward sample + N(0, 2 sigma_eps^2) (its own separation minus that of
     g*), integrated forward again with the fixed model to t;
  3. the stored coverage of the earlier search steps is re-applied along the replayed paths (negative evidence),
     and the undetected mass mu is reset to the mean of the replayed miss likelihood.
Later detections only remove the target. The backward step uses the fixed model's own dynamics and diffusion."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .spb import NestedPF


class BackwardReseedPF(NestedPF):
    def __init__(self, model, **kw):
        kw.pop("mode", None)
        super().__init__("fixed", model, **kw)
        self.name = kw.get("name") or "B6-backward"

    def reset(self, env):
        super().reset(env)
        self.sweeps, self.reseeded = [], False

    def _fake(self, nb, n, off):
        return SimpleNamespace(Z=nb.Z, S=np.zeros((1, 1, n, 1)), lam_off=np.array([off]))

    def _integrate(self, env, nb, X, t_from, t_to, rng, sign, off=0.0):
        """Fixed-model integration of X (1, 1, n, 2) from t_from to t_to (sign -1: backward), same schemes as forward:
        Euler with dt_s during the search, RK2 midpoint with delay_dt during the delay. off: class leeway offset."""
        fake = self._fake(nb, X.shape[2], off)
        t = t_from
        while sign * (t_to - t) > 1e-9:
            in_delay = t < -1e-9 if sign > 0 else t <= 1e-9
            if in_delay:
                bound = min(0.0, t_to) if sign > 0 else t_to
                h = min(self.delay_dt, abs(bound - t))
                k1 = sign * self._velocity(env, fake, X, t)
                k2 = sign * self._velocity(env, fake, X + 0.5 * h * k1, t + 0.5 * sign * h)
                X = X + h * k2
            else:
                bound = t_to if sign > 0 else max(0.0, t_to)
                h = min(env.cfg.dt_s, abs(bound - t))
                X = X + h * sign * self._velocity(env, fake, X, t)
            X = X + rng.normal(0, np.sqrt(2 * self.D * h), X.shape)
            t += sign * h
        return X

    def update(self, env, start, end, confirmed):
        if confirmed and not self.reseeded:
            self._reseed(env, int(next(iter(confirmed))), np.asarray(confirmed[next(iter(confirmed))], float))
        super().update(env, start, end, confirmed)
        self.sweeps.append((start.copy(), end.copy()))

    def _reseed(self, env, g_star, y):
        from .nested import SegmentSweep
        nb, _ = self.groups[0]
        rng, c, n = env.belief_rng, env.cfg, nb.shape[2]
        t_now = float(env.t)
        X = (y + rng.normal(0, np.sqrt(self.R), (n, 2)))[None, None]
        x0 = self._integrate(env, nb, X, t_now, -float(env.delay_s), rng, -1, nb.lam_off[g_star])[0, 0]
        rem = [g for g in range(nb.shape[1]) if g != g_star and not nb.found[g]]
        for g in rem:
            Y = (x0[rng.integers(n, size=n)] + rng.normal(0, np.sqrt(2) * self.model.sigma_eps_m, (n, 2)))[None, None]
            og = nb.lam_off[g]
            Y = self._integrate(env, nb, Y, -float(env.delay_s), 0.0, rng, +1, og)
            logL = np.zeros(n)
            t = 0.0
            for a, b in self.sweeps:  # earlier search steps; the current step is applied by update_negative
                Y = self._integrate(env, nb, Y, t, t + c.dt_s, rng, +1, og)
                t += c.dt_s
                logL += SegmentSweep(a, b, c.detection_p, c.sensing_m).log_miss(Y[0, 0])
            Y = self._integrate(env, nb, Y, t, t_now, rng, +1, og)
            w = np.exp(logL - logL.max())
            nb.X[0, g] = Y[0, 0]
            nb.w[0, g] = w / w.sum()
            nb.logL[0, g] = logL
            nb.mu[g] = float(np.exp(logL).mean())
        self.reseeded = True
