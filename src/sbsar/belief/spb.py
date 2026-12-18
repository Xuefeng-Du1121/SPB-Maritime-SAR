"""Nested-particle beliefs over the incident model of 01 sec 1.3: B0 fixed model, B1 inflated diffusion,
B2 independent augmentation, B3/B4 shared parameters (full / hierarchical leeway), B5 oracle psi (01 sec 3).

All are one code path with an equal particle budget per target: B0, B1, B5 use one outer member with n_flat inner
particles; B2 gives every target its own outer ensemble (M x N); B3/B4 share one outer ensemble across targets.
Positions in metres in the environment frame; times relative to the start of the search.

v2 (2026-10-26, after the first SBC run, 01 sec 8.4): inner clouds are never resampled (inner weights stay
proportional to exp(logL), as in the anchor paper's filter); after an outer resampling the members are rejuvenated
by Metropolis-Hastings moves of their shared offset (target: LKP prior x stored detection likelihoods x stored
coverage along the translated paths) and Liu-West moves of (b, lambda, phi); a detection translates the clouds and
the member's LKP x0 but does not update (b, lambda, phi)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detection import update_positive
from .nested import NestedBelief, SegmentSweep, systematic


@dataclass(frozen=True)
class IncidentModel:
    """Generative incident model (01 sec 1.3); used by the Tier S truth and, as the prior, by the beliefs."""
    sigma0_m: float = 2000.0       # last-known-position error, per axis
    sigma_eps_m: float = 500.0     # initial separation of a target from the incident point, per axis
    sigma_b_mps: float = 0.1       # stationary sd of the shared current bias (OU), per axis
    tau_b_s: float = 43200.0       # OU correlation time
    lam_mean: float = 0.015        # leeway rate (fraction of the 10-m wind)
    lam_sd: float = 0.005
    phi_mean_deg: float = 0.0      # leeway angle relative to the wind direction
    phi_sd_deg: float = 15.0
    sigma_nu: float = 0.0          # individual leeway-rate offset (hierarchical model, B4)
    diffusion_m2s: float = 2.0     # individual diffusivity
    class_lam_offset: tuple = (0.0,)  # known leeway-rate offset of target class c (env.target_class), added to lambda


def class_offsets(env, model):
    """Per-target leeway-rate offset from the public target class (01 sec 1.3; e.g. LASER drogued 0, undrogued
    +0.017 after Haza et al. 2019). Every belief uses it, so the comparison between beliefs is unaffected."""
    cls = np.asarray(getattr(env, "target_class", np.zeros(env.cfg.n_targets, int)), int)
    return np.asarray(model.class_lam_offset, float)[cls]


def rotate(phi, w):
    c, s = np.cos(phi), np.sin(phi)
    return np.stack([c * w[..., 0] - s * w[..., 1], s * w[..., 0] + c * w[..., 1]], -1)


def ou_step(b, dt, sigma, tau, rng):
    if sigma == 0:
        return b
    e = np.exp(-dt / tau)
    return e * b + sigma * np.sqrt(1 - e * e) * rng.standard_normal(b.shape)


def _logmeanexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.mean(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


MODES = ("fixed", "independent", "shared", "oracle")


class NestedPF:
    def __init__(self, mode, model, M=32, N=64, n_flat=2048, diffusion_m2s=None, delay_dt_s=600.0,
                 scheme="A", recompute=True, liu_west_a=0.98, resample_threshold=0.5, n_mh=3, mh_scale=0.5,
                 name=None, track_entropy=False, rqmc=False):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode, self.model, self.M, self.N, self.n_flat = mode, model, M, N, n_flat
        self.D = model.diffusion_m2s if diffusion_m2s is None else float(diffusion_m2s)
        self.delay_dt, self.scheme, self.recompute, self.a = float(delay_dt_s), scheme, recompute, liu_west_a
        self.threshold, self.n_mh, self.mh_scale = resample_threshold, n_mh, mh_scale
        self.name = name or mode
        self.track_entropy, self.rqmc = track_entropy, rqmc

    # ---- construction --------------------------------------------------------------------------------------
    def _normal(self, rng, shape):
        """Standard normals; with rqmc=True the leading axis is a scrambled-Sobol design over the trailing
        dimensions (inverse normal CDF), a fresh scrambling per call (E6)."""
        if not self.rqmc:
            return rng.standard_normal(shape)
        from scipy.stats import norm, qmc
        n, d = shape[0], int(np.prod(shape[1:]))
        u = qmc.Sobol(d, scramble=True, seed=rng).random(n)
        return norm.ppf(np.clip(u, 1e-12, 1 - 1e-12)).reshape(shape)

    def _sample_group(self, rng, mu0, G):
        """Z columns: b_x, b_y, lambda, phi, x0_x, x0_y."""
        m, M, N = self.model, self.M, self.N
        if self.rqmc:
            u = self._normal(rng, (M, 6))
            x0 = mu0 + m.sigma0_m * u[:, 4:6]
            X = x0[:, None, None, :] + m.sigma_eps_m * np.moveaxis(self._normal(rng, (N, M, G, 2)), 0, 2)
            Z = np.column_stack([m.sigma_b_mps * u[:, :2], m.lam_mean + m.lam_sd * u[:, 2],
                                 np.deg2rad(m.phi_mean_deg) + np.deg2rad(m.phi_sd_deg) * u[:, 3], x0])
        else:  # unchanged draw order (earlier results reproduce bit for bit)
            x0 = mu0 + rng.normal(0, m.sigma0_m, (M, 2))
            X = x0[:, None, None, :] + rng.normal(0, m.sigma_eps_m, (M, G, N, 2))
            Z = np.column_stack([rng.normal(0, m.sigma_b_mps, (M, 2)), rng.normal(m.lam_mean, m.lam_sd, M),
                                 rng.normal(np.deg2rad(m.phi_mean_deg), np.deg2rad(m.phi_sd_deg), M), x0])
        S = rng.normal(0, m.sigma_nu, (M, G, N, 1)) if m.sigma_nu > 0 else np.zeros((M, G, N, 1))
        return NestedBelief.from_samples(X, Z, S, store_paths=True)

    def reset(self, env):
        m, G, rng = self.model, env.cfg.n_targets, env.belief_rng
        self.mu0 = np.asarray(env.lkp_xy, float)
        self.R = env.cfg.position_noise_m ** 2
        if self.mode in ("fixed", "oracle"):
            if self.mode == "oracle":
                psi = env.oracle_psi()
                X = psi["x0"] + rng.normal(0, m.sigma_eps_m, (1, G, self.n_flat, 2))
                Z = np.array([[0.0, 0.0, psi["lam_class"], psi["phi"]]])
            else:
                s = np.hypot(m.sigma0_m, m.sigma_eps_m)
                if self.rqmc:
                    X = self.mu0 + s * np.moveaxis(self._normal(rng, (self.n_flat, G, 2)), 0, 1)[None]
                else:
                    X = self.mu0 + rng.normal(0, s, (1, G, self.n_flat, 2))
                Z = np.array([[0.0, 0.0, m.lam_mean, np.deg2rad(m.phi_mean_deg)]])
            S = rng.normal(0, m.sigma_nu, (1, G, self.n_flat, 1)) if m.sigma_nu > 0 else np.zeros((1, G, self.n_flat, 1))
            self.groups = [(NestedBelief.from_samples(X, Z, S, store_paths=False), list(range(G)))]
        elif self.mode == "shared":
            self.groups = [(self._sample_group(rng, self.mu0, G), list(range(G)))]
        else:
            self.groups = [(self._sample_group(rng, self.mu0, 1), [g]) for g in range(G)]
        self.where = {g: (i, k) for i, (_, ids) in enumerate(self.groups) for k, g in enumerate(ids)}
        off = class_offsets(env, m)
        for nb, ids in self.groups:
            nb.lam_off = off[ids]
        self.dets = [[] for _ in self.groups]  # per group: dict(y, h (M,2), Sinv) of past detections
        self.n_outer_resample, self.n_mh_accept, self.n_mh_total = 0, 0, 0
        self.dH = {"pos": 0.0, "neg": 0.0}  # psi entropy change on detection / non-detection steps (summed over groups)
        self.transfers = []  # E4: posterior means of the remaining targets before / after each single detection
        self._propagate_delay(env)

    # ---- dynamics --------------------------------------------------------------------------------------------
    def _velocity(self, env, nb, X, t):
        flat = X.reshape(-1, 2)
        u = env.flow(flat, t).reshape(X.shape)
        w = env.wind(flat, t).reshape(X.shape)
        Z = nb.Z
        lam = Z[:, 2][:, None, None] + nb.lam_off[None, :, None] + nb.S[..., 0]
        return u + Z[:, None, None, :2] + lam[..., None] * rotate(Z[:, 3][:, None, None], w)

    def _set_bias(self, env, nb, t):
        if self.mode == "oracle":
            nb.Z[:, :2] = env.oracle_psi()["b"](t)

    def _advance_bias(self, nb, dt, rng):
        if self.mode in ("shared", "independent"):
            nb.Z[:, :2] = ou_step(nb.Z[:, :2], dt, self.model.sigma_b_mps, self.model.tau_b_s, rng)

    def _propagate_delay(self, env):
        """Incident to start of search: no evidence; RK2 midpoint with step delay_dt (01 sec 2.2 step 1)."""
        rng, t = env.belief_rng, -float(env.delay_s)
        while t < -1e-9:
            h = min(self.delay_dt, -t)
            for nb, _ in self.groups:
                self._set_bias(env, nb, t)
                k1 = self._velocity(env, nb, nb.X, t)
                k2 = self._velocity(env, nb, nb.X + 0.5 * h * k1, t + 0.5 * h)
                nb.X = nb.X + h * k2 + rng.normal(0, np.sqrt(2 * self.D * h), nb.X.shape)
                self._advance_bias(nb, h, rng)
            t += h

    def propagate(self, env):
        rng, dt, t = env.belief_rng, env.cfg.dt_s, env.t
        for nb, _ in self.groups:
            self._set_bias(env, nb, t)
            nb.X = nb.X + self._velocity(env, nb, nb.X, t) * dt + rng.normal(0, np.sqrt(2 * self.D * dt), nb.X.shape)
            self._advance_bias(nb, dt, rng)

    # ---- evidence ----------------------------------------------------------------------------------------------
    def _liu_west(self, z, W, rng):
        zb = W @ z
        d = z - zb
        C = (d * W[:, None]).T @ d
        vals, vecs = np.linalg.eigh(C)
        L = vecs * np.sqrt(np.clip(vals, 0.0, None))
        return self.a * z + (1 - self.a) * zb + np.sqrt(1 - self.a ** 2) * rng.standard_normal(z.shape) @ L.T

    def _log_target(self, nb, dets, rem, x0, d, newL):
        """log of LKP prior x detection likelihoods x member coverage likelihood, translated by d (M,2)."""
        s0 = self.model.sigma0_m ** 2
        lp = -0.5 * ((x0 + d - self.mu0) ** 2).sum(1) / s0
        for det in dets:
            r = det["y"] - det["h"] - d
            lp -= 0.5 * np.einsum("mi,ij,mj->m", r, det["Sinv"], r)
        if rem and newL is not None:
            lp += _logmeanexp(newL, axis=2).sum(1)
        return lp

    def _member_logL(self, nb, rem, d):
        if not nb.coverage:
            return None
        L = np.zeros((nb.shape[0], len(rem), nb.shape[2]))
        for sweep, p in zip(nb.coverage, nb.paths):
            L += sweep.log_miss(p[:, rem] + d[:, None, None, :])
        return L

    def _move(self, nb, gi, rng):
        """Metropolis-Hastings rejuvenation of each member's shared offset (common translation of its clouds)."""
        rem = [g for g in range(nb.shape[1]) if not nb.found[g]]
        if not rem:
            return
        M = nb.shape[0]
        x0 = nb.Z[:, 4:6]
        C = np.cov(x0.T) + 1e-6 * np.eye(2)
        step = self.mh_scale * np.linalg.cholesky(C)
        zero = np.zeros((M, 2))
        cur_L = nb.logL[:, rem] if nb.coverage else None
        cur = self._log_target(nb, self.dets[gi], rem, x0, zero, cur_L)
        for _ in range(self.n_mh):
            d = rng.standard_normal((M, 2)) @ step.T
            newL = self._member_logL(nb, rem, d)
            prop = self._log_target(nb, self.dets[gi], rem, x0, d, newL)
            acc = np.log(rng.random(M)) < prop - cur
            self.n_mh_total += M
            self.n_mh_accept += int(acc.sum())
            if not acc.any():
                continue
            da = np.where(acc[:, None], d, 0.0)
            nb.translate(rem, np.repeat(da[:, None, :], len(rem), axis=1))
            nb.Z[:, 4:6] += da
            for det in self.dets[gi]:
                det["h"] = det["h"] + da
            if newL is not None:
                L = nb.logL[:, rem]
                L[acc] = newL[acc]
                nb.logL[:, rem] = L
                ww = np.exp(L - L.max(axis=2, keepdims=True))
                nb.w[:, rem] = ww / ww.sum(axis=2, keepdims=True)
            cur = np.where(acc, prop, cur)

    @staticmethod
    def _mean(nb, k):
        x, w, _ = nb.particles(k)
        return w @ x

    def _psi_entropy(self, nb):
        """Gaussian entropy (nats) of the weighted outer (b_x, b_y, x0_x, x0_y); E2 information decomposition."""
        z = nb.Z[:, [0, 1, 4, 5]]
        d = z - nb.W @ z
        C = (d * nb.W[:, None]).T @ d + 1e-9 * np.eye(4)
        sign, logdet = np.linalg.slogdet(C)
        return 0.5 * logdet + 2.0 * (1.0 + np.log(2 * np.pi)) if sign > 0 else np.nan

    def update(self, env, start, end, confirmed):
        c, rng = env.cfg, env.belief_rng
        sweep = SegmentSweep(start, end, c.detection_p, c.sensing_m)
        for gi, (nb, ids) in enumerate(self.groups):
            loc = {ids.index(g): np.asarray(y, float) for g, y in confirmed.items() if g in ids}
            track = self.track_entropy and self.mode in ("shared", "independent")
            h0 = self._psi_entropy(nb) if track else None
            if env.coverage_update_enabled:
                nb.update_negative(sweep, skip=set(loc))
            rem_ids = [g for k, g in enumerate(ids) if not nb.found[k] and k not in loc]
            record = self.mode == "shared" and len(loc) == 1 and rem_ids
            if record:
                before = {g: self._mean(nb, ids.index(g)) for g in rem_ids}
            for k, y in loc.items():
                if self.mode == "shared":
                    info = update_positive(nb, k, y, self.R, rng, scheme=self.scheme, recompute=self.recompute,
                                           update_z=False)
                    if info is not None and info["rem"]:
                        dbar = info["delta"].mean(axis=1)
                        nb.Z[:, 4:6] += dbar
                        for det in self.dets[gi]:
                            det["h"] = det["h"] + dbar
                        self.dets[gi].append(dict(y=y, h=info["h"] + dbar, Sinv=np.linalg.inv(info["Sy"])))
                else:
                    nb.found[k], nb.mu[k] = True, 0.0
            self._maintain(gi, nb, rng)
            if record:
                self.transfers.append(dict(t=float(env.t), found=int(ids[next(iter(loc))]),
                                           before={g: v.tolist() for g, v in before.items()},
                                           after={g: self._mean(nb, ids.index(g)).tolist() for g in rem_ids}))
            if track:
                dh = self._psi_entropy(nb) - h0
                if np.isfinite(dh):
                    self.dH["pos" if loc else "neg"] += float(dh)

    def _maintain(self, gi, nb, rng):
        """Outer resampling when ESS < threshold * M, then Liu-West on (b, lambda, phi) and MH on the offset."""
        M = nb.shape[0]
        if M > 1 and nb.outer_ess() < self.threshold * M:
            idx = systematic(nb.W, M, rng)
            nb.reindex_outer(idx)
            for det in self.dets[gi]:
                det["h"] = det["h"][idx]
            self.n_outer_resample += 1
            nb.Z[:, :4] = self._liu_west(nb.Z[:, :4], nb.W, rng)
            self._move(nb, gi, rng)

    # ---- outputs -----------------------------------------------------------------------------------------------
    def pvf_particles(self, env, g):
        i, k = self.where[g]
        x, wt, mu = self.groups[i][0].particles(k)
        return x, (mu * wt if env.cfg.coverage_mode == "intensity" else wt)

    def position_samples(self, g):
        i, k = self.where[g]
        x, wt, _ = self.groups[i][0].particles(k)
        return x, wt

    def psi_samples(self, g):
        """Outer members of the group holding target g: (Z rows [b_x, b_y, lam, phi], weights)."""
        nb = self.groups[self.where[g][0]][0]
        return nb.Z[:, :4].copy(), nb.W.copy()

    def diagnostics(self):
        return {"outer_ess": [float(nb.outer_ess()) for nb, _ in self.groups], "n_outer_resample": self.n_outer_resample,
                "mh_accept": self.n_mh_accept / max(self.n_mh_total, 1), "dH_pos": self.dH["pos"], "dH_neg": self.dH["neg"]}
