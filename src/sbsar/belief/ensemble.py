"""B7: multi-product forecast ensemble (01 sec 3), on top of the fixed model B1.

One outer member per current product (env.flow_products; product 0 is the forecast every other belief uses), each
with n_flat / K inner particles per target from the same LKP prior and the fixed model's leeway and diffusion.
The outer weights are the posterior probabilities of the products: they are updated by the negative evidence and
never resampled. A detection only removes the found target (no transfer between targets)."""
from __future__ import annotations

import numpy as np

from .nested import NestedBelief
from .spb import NestedPF, class_offsets, rotate


class EnsembleMixPF(NestedPF):
    def __init__(self, model, **kw):
        kw.pop("mode", None)
        super().__init__("fixed", model, **kw)
        self.name = kw.get("name") or "B7-ensemble"

    def reset(self, env):
        m, G, rng = self.model, env.cfg.n_targets, env.belief_rng
        K = len(env.flow_products)
        if K < 2 or self.n_flat % K:
            raise ValueError("need at least two products and n_flat divisible by their number")
        self.mu0 = np.asarray(env.lkp_xy, float)
        self.R = env.cfg.position_noise_m ** 2
        n = self.n_flat // K
        X = self.mu0 + rng.normal(0, np.hypot(m.sigma0_m, m.sigma_eps_m), (K, G, n, 2))
        Z = np.tile([0.0, 0.0, m.lam_mean, np.deg2rad(m.phi_mean_deg)], (K, 1))
        S = rng.normal(0, m.sigma_nu, (K, G, n, 1)) if m.sigma_nu > 0 else np.zeros((K, G, n, 1))
        self.groups = [(NestedBelief.from_samples(X, Z, S, store_paths=False), list(range(G)))]
        self.groups[0][0].lam_off = class_offsets(env, m)
        self.where = {g: (0, g) for g in range(G)}
        self.dets = [[]]
        self.n_outer_resample, self.n_mh_accept, self.n_mh_total = 0, 0, 0
        self._propagate_delay(env)

    def _velocity(self, env, nb, X, t):
        K, G, n, _ = X.shape
        u = np.stack([env.flow_product(k, X[k].reshape(-1, 2), t).reshape(G, n, 2) for k in range(K)])
        w = env.wind(X.reshape(-1, 2), t).reshape(X.shape)
        Z = nb.Z
        lam = Z[:, 2][:, None, None] + nb.lam_off[None, :, None] + nb.S[..., 0]
        return u + Z[:, None, None, :2] + lam[..., None] * rotate(Z[:, 3][:, None, None], w)

    def _maintain(self, gi, nb, rng):
        pass  # product weights are posterior probabilities; no resampling, no jitter

    def diagnostics(self):
        d = super().diagnostics()
        d["product_weights"] = self.groups[0][0].W.tolist()
        return d
