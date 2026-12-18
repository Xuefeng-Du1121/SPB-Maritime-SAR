"""Tier S (01 sec 6.1): the anchor paper's forcing with a structured drift error and a search delay.

The incident happens at the scenario time t0 = start_utc of an anchor-paper scenario at its origin (the last known
position, LKP); the search starts at t_s = t0 + delay. The search region is centred on the LKP advected over the
delay by the forecast current plus the prior-mean leeway (the fixed-model forecast), the same for every belief.
Truth: shared LKP error x0, individual separation eps_g, shared OU current bias b(t), shared class leeway
(lambda, phi) with optional individual offset nu_g, individual diffusion; Euler steps of dt_s throughout.
Forcing for the truth and the beliefs is the same historical analysis: the error is only in psi."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from peva_sim.real_env import LocalFrame

from .belief.spb import IncidentModel, ou_step, rotate
from .env_spb import SPBSearchEnv
from .forcing import FieldSampler, load_wind

ROOT = Path(__file__).resolve().parents[2]
INV = ROOT / "configs/formal-ocean-forcing-inventory-v1.json"


class TierSEnv(SPBSearchEnv):
    def __init__(self, field, wind_field, lkp_lonlat, t0_utc, delay_s, config, truth=IncidentModel(),
                 centre_model=None, belief=None, expose_confirmations=False, alt_currents=(), forecast_lag_s=None,
                 truth_class=None, class_known=True, report_drop=0.0, identity_known=True):
        if delay_s < 0 or not np.isclose(delay_s / config.dt_s, round(delay_s / config.dt_s)):
            raise ValueError("delay must be a nonnegative multiple of dt_s")
        self.current, self.windf = FieldSampler(field), FieldSampler(wind_field)
        self._alt = [(FieldSampler(f), float(shift)) for f, shift in alt_currents]  # B7: extra current products
        self.truth_model, self.delay_s, self.t0_utc = truth, float(delay_s), float(t0_utc)
        self.forecast_lag_s = None if forecast_lag_s is None else float(forecast_lag_s)
        cm = centre_model or truth
        tmp = LocalFrame(np.asarray(lkp_lonlat, float), config.region_m)

        def vel(p, s):
            return (self._sample(self.current, tmp, p, self._ftime(s))
                    + cm.lam_mean * rotate(np.deg2rad(cm.phi_mean_deg), self._sample(self.windf, tmp, p, s)))

        x = np.full((1, 2), config.region_m / 2)
        t, end = self.t0_utc, self.t0_utc + delay_s
        while t < end - 1e-9:
            h = min(600.0, end - t)
            x = x + h * vel(x + 0.5 * h * vel(x, t), t + 0.5 * h)
            t += h
        super().__init__(field, tmp.inverse(x)[0], end, config, belief=belief,
                         expose_confirmations=expose_confirmations,
                         truth_diffusion_range=(truth.diffusion_m2s, truth.diffusion_m2s), drift_error_bound_mps=0.0,
                         report_drop=report_drop, identity_known=identity_known)
        self.lkp_lonlat = np.asarray(lkp_lonlat, float)
        self.lkp_xy = self.frame.project(self.lkp_lonlat)
        # E5: true object class per target (offset truth.class_lam_offset[c]); beliefs see it only if class_known
        self.truth_class = None if truth_class is None else np.asarray(truth_class, int)
        self.target_class = (self.truth_class if class_known and self.truth_class is not None
                             else np.zeros(config.n_targets, int))

    @staticmethod
    def _sample(sampler, frame, xy, t_abs):
        ll = frame.inverse(xy)
        return sampler.query(t_abs, ll[..., 1], ll[..., 0])

    def _ftime(self, t_abs):
        """Forecast valid time: the analysis itself, or a persistence forecast frozen at t0 - lag (01 sec 6.3)."""
        return t_abs if self.forecast_lag_s is None else self.t0_utc - self.forecast_lag_s

    def flow(self, xy, t):
        """Forecast current: seen by the beliefs and used to centre the region."""
        return self._sample(self.current, self.frame, xy, self._ftime(self.start_utc + t))

    def _truth_flow(self, xy, t):
        return self._sample(self.current, self.frame, xy, self.start_utc + t)

    def wind(self, xy, t):
        return self._sample(self.windf, self.frame, xy, self.start_utc + t)

    @property
    def flow_products(self):
        return [None] + self._alt

    def flow_product(self, k, xy, t):
        """Product 0 is the forecast current (the analysis unless forecast_lag_s is set); k > 0: alt_currents[k-1]."""
        if k == 0:
            return self.flow(xy, t)
        s, shift = self._alt[k - 1]
        return self._sample(s, self.frame, xy, self.start_utc + t + shift)

    def _truth_velocity(self, X, b, t):
        return self._truth_flow(X, t) + b + self._lam[:, None] * rotate(self._phi, self.wind(X, t))

    def _after_world_reset(self):
        tm, rng, G, dt = self.truth_model, self.world_rng, self.cfg.n_targets, self.cfg.dt_s
        x0 = self.lkp_xy + rng.normal(0, tm.sigma0_m, 2)
        X = x0 + rng.normal(0, tm.sigma_eps_m, (G, 2))
        lam_class = rng.normal(tm.lam_mean, tm.lam_sd)
        phi = rng.normal(np.deg2rad(tm.phi_mean_deg), np.deg2rad(tm.phi_sd_deg))
        self._lam = lam_class + (rng.normal(0, tm.sigma_nu, G) if tm.sigma_nu > 0 else np.zeros(G))
        if self.truth_class is not None:  # E5: heterogeneous classes (e.g. life raft + persons in water); no rng draw
            self._lam = self._lam + np.asarray(tm.class_lam_offset, float)[self.truth_class]
        self._phi = np.full(G, phi)
        b = rng.normal(0, tm.sigma_b_mps, 2)
        n = int(round(self.delay_s / dt))
        hist = np.empty((n + 1, 2))
        t = -self.delay_s
        for k in range(n):
            hist[k] = b
            X = X + self._truth_velocity(X, b, t) * dt + rng.normal(0, np.sqrt(2 * tm.diffusion_m2s * dt), X.shape)
            b = ou_step(b, dt, tm.sigma_b_mps, tm.tau_b_s, rng)
            t += dt
        hist[n] = b
        self._b_hist, self._b, self._b_used = hist, b, b.copy()
        self._psi = dict(x0=x0, lam_class=float(lam_class), phi=float(phi))
        self.targets = X
        r = self.cfg.region_m
        self.outside_at_start = float(np.mean(np.any((X < 0) | (X > r), axis=1)))

    def advance_targets(self, next_time):
        c, tm = self.cfg, self.truth_model
        if not np.isclose(next_time, self.t + c.dt_s):
            raise ValueError("One fixed integration step required")
        X, b = self.targets, self._b
        noise = self.world_rng.normal(0, np.sqrt(2 * tm.diffusion_m2s * c.dt_s), X.shape)
        new = X + self._truth_velocity(X, b, self.t) * c.dt_s + noise
        self._b_used = b.copy()
        self._b = ou_step(b, c.dt_s, tm.sigma_b_mps, tm.tau_b_s, self.world_rng)
        return new

    def oracle_psi(self):
        """True shared parameters, for the oracle belief (B5) and for evaluation only."""
        dt, n = self.cfg.dt_s, len(self._b_hist) - 1

        def b(t):
            if t < 0:
                return self._b_hist[int(np.clip(np.floor((t + self.delay_s) / dt + 1e-9), 0, n))]
            return self._b_used

        return dict(self._psi, b=b, b_now=self._b.copy())

    def info(self):
        out = super().info()
        out["outside_at_start"] = getattr(self, "outside_at_start", float("nan"))
        return out


def load(split=None):
    """Anchor-paper forcing (hash-checked), wind, and the anchor scenarios of `split` (all if None)."""
    from peva_sim.ocean_training_pool import OceanTrainingPool
    os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")
    pool = OceanTrainingPool(INV)
    rows = [r for r in json.loads(INV.read_text())["scenarios"] if split is None or r["split"] == split]
    return pool, load_wind(), rows


def make_env(pool, wind, row, delay_s, belief, truth=IncidentModel(), **kw):
    return TierSEnv(pool.field, wind, row["origin_lonlat"], row["start_utc"], delay_s, pool.cfg,
                    truth=truth, belief=belief, **kw)
