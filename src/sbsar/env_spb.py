"""SPBSearchEnv: OceanForcedSAR with the belief moved behind the Belief interface (05 sec 4.2).

UAV kinematics, geofence, sensing, clutter, radio and reward are the lines of MaritimeSAR.step, unchanged and in
the same order. Only the two belief blocks (propagation, coverage reweighting) and pvf() read from self.belief.
With LegacyPF the environment reproduces OceanForcedSAR bit for bit (tests/sbsar/test_m1_regression.py).
While belief code runs, reading the true targets or the world random stream raises (01 sec 5, principle 2)."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from peva_sim.env import geofence_velocity, segment_distance
from peva_sim.ocean_forced_env import OceanForcedSAR

from .belief.legacy_pf import LegacyPF


def _guarded_attribute(key):
    def get(self):
        if self.__dict__.get("_belief_active"):
            raise RuntimeError(f"belief code must not read {key.lstrip('_')}")
        return self.__dict__[key]

    def put(self, value):
        self.__dict__[key] = value

    return property(get, put)


class SPBSearchEnv(OceanForcedSAR):
    targets = _guarded_attribute("_targets")
    world_rng = _guarded_attribute("_world_rng")

    def __init__(self, *args, belief=None, expose_confirmations=False, report_drop=0.0, identity_known=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.belief = belief if belief is not None else LegacyPF()
        self.expose_confirmations = expose_confirmations  # off: observations identical to OceanForcedSAR
        self.report_drop, self.identity_known = float(report_drop), bool(identity_known)  # E8; defaults = unchanged

    @contextmanager
    def as_belief(self):
        self._belief_active = True
        try:
            yield
        finally:
            self._belief_active = False

    def observation(self):
        obs = super().observation()
        if self.expose_confirmations:
            obs["confirmed_ids"] = sorted(self.confirmed)
        return obs

    def _after_world_reset(self):
        """Hook for subclasses that construct their own truth (Tier S, Tier R) before the belief is reset."""

    def _belief_found_mask(self):
        m = np.zeros(self.cfg.n_targets, bool)
        m[list(self.belief_found)] = True
        return m

    def _degrade_reports(self, confirmed):
        """E8 (02 sec 6.5): drop each detection report with probability report_drop (own stream, so the world and the
        sensor are unchanged), and without identity relabel the surviving positions by a Hungarian assignment to the
        belief's remaining targets under moment-matched Gaussians N(y; m_g, C_g + R)."""
        from scipy.optimize import linear_sum_assignment
        kept = {g: y for g, y in sorted(confirmed.items()) if self.report_rng.random() >= self.report_drop}
        if self.identity_known:
            return kept
        ys = list(kept.values())
        rem = [g for g in range(self.cfg.n_targets) if g not in self.belief_found]
        if not ys or not rem:
            return {}
        R = self.cfg.position_noise_m ** 2
        cost = np.zeros((len(ys), len(rem)))
        with self.as_belief():
            for j, g in enumerate(rem):
                x, w = self.belief.position_samples(g)
                m = w @ x
                C = ((x - m) * w[:, None]).T @ (x - m) + R * np.eye(2)
                Ci, (_, ld) = np.linalg.inv(C), np.linalg.slogdet(C)
                for i, y in enumerate(ys):
                    r = y - m
                    cost[i, j] = 0.5 * (r @ Ci @ r + ld)
        rows, cols = linear_sum_assignment(cost)
        return {rem[j]: ys[i] for i, j in zip(rows, cols)}

    def reset(self, seed=0):
        self.confirmed = {}  # before the parent's reset, whose observation() call reads it
        self.belief_found = {}  # targets the belief has been told about (differs from found only in E8)
        self.report_rng = np.random.default_rng([int(seed), 8])
        enabled = self.value_density_enabled
        self.value_density_enabled = False  # the parent's observation is discarded; avoid a belief read before reset
        try:
            super().reset(seed)
        finally:
            self.value_density_enabled = enabled
        self._after_world_reset()
        with self.as_belief():
            self.belief.reset(self)
        return self.observation(), self.info()

    def pvf(self):
        c = self.cfg
        h = max(c.sensing_m, c.prior_sigma_m * c.particles ** (-1 / 6))
        value = np.zeros(len(self.grid))
        removed = self.found if self.report_drop == 0 and self.identity_known else self._belief_found_mask()
        for g in range(c.n_targets):
            if removed[g]:
                continue
            with self.as_belief():
                x, w = self.belief.pvf_particles(self, g)
            for j in range(0, len(self.grid), 32):
                d = (self.grid[j:j + 32, None] - x[None]) / h
                value[j:j + 32] += np.exp(-.5 * np.sum(d * d, -1)) @ w / (2 * np.pi * h * h)
        return value * c.detection_p * np.exp(-self.t / c.survival_tau_s)

    def step(self, actions, messages=None):
        if not self.ready or self.done:
            raise RuntimeError("reset required before stepping")
        if messages is not None and getattr(self, "_exchange_stamp", None) == (id(self.world_rng), self.t):
            raise ValueError("pre-action exchange already sent this step's packets")
        c = self.cfg
        a = np.asarray(actions, dtype=float)
        if a.shape != (c.n_uavs, 2) or not np.isfinite(a).all():
            raise ValueError("actions must be finite (n_uavs,2) velocities in m/s")
        if messages is None:
            messages = [b""] * c.n_uavs
        if len(messages) != c.n_uavs or any(not isinstance(m, bytes) or len(m) > c.payload_budget_bytes for m in messages):
            raise ValueError("messages must be bytes within per-UAV payload budget")
        a = a * np.minimum(1., c.speed_mps / np.maximum(np.linalg.norm(a, axis=1), 1e-12))[:, None]
        start = self.uavs.copy()
        a, self.uavs, intervened = geofence_velocity(start, a, c.dt_s, c.region_m)
        self.geofence_interventions += int(intervened.sum())
        self.targets = self.advance_targets(self.t + c.dt_s)
        with self.as_belief():
            self.belief.propagate(self)
        self.t += c.dt_s
        dist = segment_distance(self.targets, start, self.uavs)
        prob = c.detection_p * np.maximum(0, 1 - (dist / c.sensing_m) ** 2)
        hits = self.sensor_rng.random(prob.shape) < prob
        hits[self.found] = False
        new = hits.any(axis=1)
        self.detected_at[new] = self.t
        self.found |= new
        self.contacts = []
        confirmed = {}
        for i in range(c.n_uavs):
            real = self.targets[hits[:, i]] + self.sensor_rng.normal(0, c.position_noise_m, (hits[:, i].sum(), 2))
            for row, g in enumerate(np.flatnonzero(hits[:, i])):
                confirmed.setdefault(int(g), real[row].copy())  # first UAV that saw g; identity is known (upstream assumption)
            count = self.sensor_rng.poisson(c.clutter_mean)
            theta = self.sensor_rng.uniform(0, 2 * np.pi, count)
            radius = c.sensing_m * np.sqrt(self.sensor_rng.random(count))
            false = self.uavs[i] + np.column_stack((np.cos(theta), np.sin(theta))) * radius[:, None]
            self.contacts.append(np.concatenate((real, false)))
        self.confirmed.update(confirmed)
        if self.report_drop > 0 or not self.identity_known:
            confirmed = self._degrade_reports(confirmed)
        with self.as_belief():
            self.belief.update(self, start, self.uavs, confirmed)
        self.belief_found.update(confirmed)
        self.inbox = [[] for _ in range(c.n_uavs)]
        radio_dist = np.linalg.norm(self.uavs[:, None] - self.uavs[None, :], axis=-1)
        for i, payload in enumerate(messages):
            if not payload:
                continue
            self.bytes["peer_payload"] += len(payload)
            self.bytes["peer_header"] += c.header_bytes
            for j in range(c.n_uavs):
                if i != j and radio_dist[i, j] <= c.radio_range_m and self.radio_rng.random() >= c.packet_drop:
                    self.inbox[j].append((i, payload))
        self.bytes["shared_uplink"] += c.n_uavs * (16 + c.header_bytes) + int(new.sum()) * 4
        self.bytes["shared_downlink"] += len(self.grid) * 4 + 8 + c.header_bytes
        reward = float(new.sum() * np.exp(-self.t / c.survival_tau_s)
                       - c.step_cost * np.linalg.norm(a, axis=1).sum())
        terminated = bool(self.found.all())
        truncated = bool(self.t >= c.horizon_s and not terminated)
        self.done = terminated or truncated
        return self.observation(), reward, terminated, truncated, self.info()
