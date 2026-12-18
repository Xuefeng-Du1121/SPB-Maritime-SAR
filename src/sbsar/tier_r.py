"""Tier R (01 sec 6.1-6.2): recorded clustered drifter tracks replayed as co-drifting targets.

An episode is a cluster of G drifters at t0 (the incident), searched from t_s = t0 + delay. The beliefs see the
forecast forcing and an LKP prior mean mu0 (cluster centroid + LKP error); the truth is the recorded tracks,
interpolated linearly between 15-min fixes, never reflected at the region boundary. The search region is centred
on mu0 advected by the forecast current over the delay (the fixed-model forecast), the same for every belief."""
from __future__ import annotations

import calendar
import hashlib
from pathlib import Path

import netCDF4 as nc
import numpy as np

from peva_sim.real_env import LocalFrame

from .env_spb import SPBSearchEnv, _guarded_attribute
from .forcing import FieldSampler


class SurfaceField:
    """Hourly surface (u, v) of a frozen subset, with the attributes FieldSampler and OceanForcedSAR use.
    A depth axis, if present, must have length one. query() never raises on land (FieldSampler semantics)."""

    def __init__(self, path, u, v, sha256=None):
        if sha256 and hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha256:
            raise ValueError("forcing hash mismatch")
        with nc.Dataset(path) as ds:
            self.lat = np.asarray(ds["latitude"][:], float)
            self.lon = np.asarray(ds["longitude"][:], float)
            tv = ds["time"]
            d = nc.num2date(tv[:], tv.units, calendar=getattr(tv, "calendar", "standard"))
            self.time = np.array([calendar.timegm((x.year, x.month, x.day, x.hour, x.minute, x.second)) for x in d], float)

            def get(name):
                if getattr(ds[name], "units", "") not in ("m/s", "m s-1"):
                    raise ValueError("velocity must be m/s")
                a = np.ma.filled(ds[name][:].astype(float), np.nan)
                if a.ndim == 4:
                    if a.shape[1] != 1:
                        raise ValueError("expected a single depth level")
                    a = a[:, 0]
                return a

            self.u, self.v = get(u), get(v)
        for axis in (self.time, self.lat, self.lon):
            if len(axis) < 2 or not (np.diff(axis) > 0).all():
                raise ValueError("strictly increasing coordinate axes required")
        self.path = str(path)
        self._sampler = FieldSampler(self)

    def query(self, t, lat, lon):
        return self._sampler.query(t, lat, lon)

    def close(self):
        pass


class TierREnv(SPBSearchEnv):
    track_xy = _guarded_attribute("_track_xy")

    def __init__(self, current, wind, episode, config, belief=None, expose_confirmations=False, alt_currents=(),
                 report_drop=0.0, identity_known=True, forecast_lag_s=None):
        self.current, self.windf = FieldSampler(current), FieldSampler(wind)
        self._alt = [(FieldSampler(f), float(shift)) for f, shift in alt_currents]  # B7: extra current products
        self.t0_utc, self.delay_s = float(episode["t0_utc"]), float(episode["delay_s"])
        self.forecast_lag_s = None if forecast_lag_s is None else float(forecast_lag_s)
        if self.delay_s < 0 or not np.isclose(self.delay_s / config.dt_s, round(self.delay_s / config.dt_s)):
            raise ValueError("delay must be a nonnegative multiple of dt_s")
        mu0 = np.asarray(episode["mu0_lonlat"], float)
        tmp = LocalFrame(mu0, config.region_m)
        x = np.full((1, 2), config.region_m / 2)
        t, end = self.t0_utc, self.t0_utc + self.delay_s
        while t < end - 1e-9:
            h = min(600.0, end - t)
            k1 = self._sample(self.current, tmp, x, self._ftime(t))
            x = x + h * self._sample(self.current, tmp, x + 0.5 * h * k1, self._ftime(t + 0.5 * h))
            t += h
        super().__init__(current, tmp.inverse(x)[0], end, config, belief=belief,
                         expose_confirmations=expose_confirmations, truth_diffusion_range=(0.0, 0.0),
                         drift_error_bound_mps=0.0, report_drop=report_drop, identity_known=identity_known)
        self.lkp_lonlat = mu0
        self.lkp_xy = self.frame.project(mu0)
        self._t_rel = np.asarray(episode["t_utc"], float) - end
        self.track_xy = self.frame.project(np.asarray(episode["lonlat"], float))  # (G, K, 2)
        if self.track_xy.shape[0] != config.n_targets:
            raise ValueError("episode must have n_targets tracks")
        self._oracle = episode.get("oracle")
        # public object class of each target (LASER: 0 drogued, 1 undrogued), known to every belief like a SAR object type
        self.target_class = np.asarray(episode.get("target_class", [0] * config.n_targets), int)

    @staticmethod
    def _sample(sampler, frame, xy, t_abs):
        ll = frame.inverse(xy)
        return sampler.query(t_abs, ll[..., 1], ll[..., 0])

    def _ftime(self, t_abs):
        """Forecast valid time: the analysis itself, or a persistence forecast frozen at t0 - lag (as TierSEnv).
        The truth is the recorded tracks either way; the wind stays the analysis wind."""
        return t_abs if self.forecast_lag_s is None else self.t0_utc - self.forecast_lag_s

    def flow(self, xy, t):
        return self._sample(self.current, self.frame, xy, self._ftime(self.start_utc + t))

    def wind(self, xy, t):
        return self._sample(self.windf, self.frame, xy, self.start_utc + t)

    @property
    def flow_products(self):
        return [None] + self._alt

    def flow_product(self, k, xy, t):
        """Product 0 is the forecast current; product k > 0 is alt_currents[k-1] = (field, time shift in s), e.g.
        GLORYS12 daily means stamped at 00:00 are used with shift -43200 (mean centred on 12:00)."""
        if k == 0:
            return self.flow(xy, t)
        s, shift = self._alt[k - 1]
        return self._sample(s, self.frame, xy, self._ftime(self.start_utc + t) + shift)

    def _replay(self, t):
        tr, X = self._t_rel, self.track_xy
        if t < tr[0] - 1e-6 or t > tr[-1] + 1e-6:
            raise ValueError("replay outside the recorded span")
        k = int(np.clip(np.searchsorted(tr, t, side="right") - 1, 0, len(tr) - 2))
        a = (t - tr[k]) / (tr[k + 1] - tr[k])
        return (1 - a) * X[:, k] + a * X[:, k + 1]

    def _after_world_reset(self):
        self.targets = self._replay(0.0)
        r = self.cfg.region_m
        self.outside_at_start = float(np.mean(np.any((self.targets < 0) | (self.targets > r), axis=1)))

    def advance_targets(self, next_time):
        if not np.isclose(next_time, self.t + self.cfg.dt_s):
            raise ValueError("One fixed integration step required")
        return self._replay(next_time)

    def oracle_psi(self):
        """Post-hoc shared parameters for the oracle belief (B5): true centroid at t0 and b(t) = observed centroid
        velocity minus the forecast current at the centroid; no leeway (02 sec 9.2 execution rules)."""
        o = self._oracle
        if o is None:
            raise ValueError("episode has no oracle fit")
        tr, bb = np.asarray(o["t_rel"], float), np.asarray(o["b"], float)

        def b(t):
            return np.array([np.interp(t, tr, bb[:, 0]), np.interp(t, tr, bb[:, 1])])

        return dict(x0=self.frame.project(np.asarray(o["x0_lonlat"], float)), lam_class=0.0, phi=0.0, b=b,
                    b_now=b(self.t))

    def info(self):
        out = super().info()
        out["outside_at_start"] = getattr(self, "outside_at_start", float("nan"))
        return out
