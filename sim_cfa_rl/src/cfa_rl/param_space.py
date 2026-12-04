"""Rejection-free [0, 1]^d -> CFAParams action encoding.

The RL agent never touches the constrained CFA weight space directly. It emits a
vector ``a in [0, 1]^d``; :meth:`ParamSpace.to_params` maps it, through the exact
same monotone reparameterisation used by ``sim_cfa/scripts/tune_cfa.py``, into a
:class:`~sim_cfa.config.CFAParams` that always satisfies the strict-interior
weight ordering::

    0 < eta <= mu < gamma_prepos < beta <= 1 - lam*tau_n,   beta - eta > lam*tau_n

so no proposal is ever rejected. The inverse map :meth:`to_action` lets the
trainer round-trip a known-good config (e.g. ``tuned_hub.yaml``) into an action
so it can be used as a warm start or anchor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from sim_cfa.config import CFAParams, validate_weight_constraints

# Coarse discrete grids for the two horizon parameters (minutes). They match the
# grids used by the existing Sobol/Powell/OCBA tuner so results stay comparable.
TAU_D_GRID: tuple[float, ...] = (30.0, 45.0, 60.0, 75.0, 90.0, 120.0, 150.0)
TAU_L_GRID: tuple[float, ...] = (30.0, 45.0, 60.0, 75.0, 90.0, 120.0, 150.0, 180.0)
EPS_MARGIN = 0.02

_TRACK_ALIASES = {
    "standard_7d": "standard_7d",
    "standard": "standard_7d",
    "7d": "standard_7d",
    "core_hub_8d": "core_hub_8d",
    "core_hub": "core_hub_8d",
    "hub": "core_hub_8d",
    "8d": "core_hub_8d",
}


@dataclass(frozen=True)
class DimInfo:
    """Human-readable description of one action dimension."""

    name: str
    low: float
    high: float
    kind: str
    description: str


class ParamSpace:
    """Encode/decode the CFA parameter vector as an action in ``[0, 1]^d``.

    Parameters
    ----------
    track:
        ``"standard_7d"`` -> window-mode CFA (``gamma_prepos = 0``,
        ``terminal_load_cutoff = False``); ``"core_hub_8d"`` -> shift-guarded
        core-hub CFA (adds a ``gamma_prepos`` dimension).
    tau_n:
        Unit load/unload time from the simulator ops config; controls the
        ``1 - lam*tau_n`` upper bound on ``beta``.
    gp_weight_mode / hub_weight / hub_gp:
        Option-C static site weighting, pinned (not searched) for stability.
        The Fold-2 ablation showed uniform weighting is Pareto-dominant.
    """

    def __init__(
        self,
        track: str = "core_hub_8d",
        tau_n: float = 0.25,
        gp_weight_mode: str = "uniform",
        hub_weight: float = 1.0,
        hub_gp: str = "GP01",
        tau_d_grid: tuple[float, ...] = TAU_D_GRID,
        tau_l_grid: tuple[float, ...] = TAU_L_GRID,
        eps_margin: float = EPS_MARGIN,
    ) -> None:
        key = _TRACK_ALIASES.get(str(track).lower())
        if key is None:
            raise ValueError(
                f"Unknown track {track!r}; choose from {sorted(set(_TRACK_ALIASES.values()))}"
            )
        self.track = key
        self.hub_mode = key == "core_hub_8d"
        self.tau_n = float(tau_n)
        self.gp_weight_mode = str(gp_weight_mode)
        self.hub_weight = float(hub_weight)
        self.hub_gp = str(hub_gp)
        self.tau_d_grid = tuple(float(t) for t in tau_d_grid)
        self.tau_l_grid = tuple(float(t) for t in tau_l_grid)
        self.eps = float(eps_margin)

        # A guaranteed-valid action + params used as a defensive fallback.
        self._safe_action = np.full(self.dim, 0.5, dtype=np.float64)
        self._safe_params = self._encode(self._safe_action)
        self.fallback_count = 0

    # ------------------------------------------------------------------ props
    @property
    def dim(self) -> int:
        return 8 if self.hub_mode else 7

    @property
    def low(self) -> np.ndarray:
        return np.zeros(self.dim, dtype=np.float32)

    @property
    def high(self) -> np.ndarray:
        return np.ones(self.dim, dtype=np.float32)

    @property
    def bounds(self) -> np.ndarray:
        return np.stack([self.low, self.high], axis=1)

    # ------------------------------------------------------------- sampling
    def sample_uniform(self, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        return rng.random(self.dim)

    def warm_start_action(self, params: CFAParams) -> np.ndarray:
        """Action corresponding to a known-valid :class:`CFAParams`."""
        return self.to_action(params)

    # -------------------------------------------------------------- encoding
    def to_params(self, action: Any) -> CFAParams:
        """Map an action in ``[0, 1]^d`` to a valid strict-interior CFAParams."""
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape[0] != self.dim:
            raise ValueError(f"Expected action of length {self.dim}, got {a.shape[0]}")
        a = np.clip(a, 0.0, 1.0)
        try:
            p = self._encode(a)
            validate_weight_constraints(p, self.tau_n, strict_interior=True)
            return p
        except ValueError:
            # Should never trigger for in-box actions; kept as a hard guarantee.
            self.fallback_count += 1
            return self._safe_params

    def _encode(self, uc: np.ndarray) -> CFAParams:
        """Faithful reproduction of tune_cfa.u_to_params (no validation here)."""
        td_idx = min(int(uc[0] * len(self.tau_d_grid)), len(self.tau_d_grid) - 1)
        tau_d = self.tau_d_grid[td_idx]

        if self.hub_mode:
            tl_choices = self.tau_l_grid
        else:
            tl_choices = tuple(t for t in self.tau_l_grid if t >= tau_d)
        tl_idx = min(int(uc[1] * len(tl_choices)), len(tl_choices) - 1)
        tau_l = tl_choices[tl_idx]

        phi = round(float(uc[2]), 3)
        lam = round(float(0.01 * (30.0 ** uc[3])), 4)
        c = lam * self.tau_n

        beta_lo = max(0.50, 2.0 * c + 0.05)
        beta_hi = 1.0 - c
        beta = round(float(beta_lo + uc[4] * (beta_hi - beta_lo)), 4)
        beta = min(beta, round(beta_hi - 1e-6, 6))

        mu_lo = 0.10
        mu_hi = beta - (2.0 * self.eps if self.hub_mode else self.eps)
        mu = round(float(mu_lo + uc[5] * max(mu_hi - mu_lo, 0.0)), 4)

        eta_lo = self.eps
        eta_hi = min(mu, beta - c - self.eps)
        eta = round(float(eta_lo + uc[6] * max(eta_hi - eta_lo, 0.0)), 4)
        eta = min(eta, round(eta_hi - 1e-6, 6))

        if self.hub_mode:
            gamma_lo = mu + self.eps
            gamma_hi = beta - self.eps
            gamma = round(float(gamma_lo + uc[7] * max(gamma_hi - gamma_lo, 0.0)), 4)
            gamma = min(max(gamma, round(gamma_lo + 1e-6, 6)), round(gamma_hi - 1e-6, 6))
            return CFAParams(
                tau_l=tau_l,
                tau_d=tau_d,
                phi=phi,
                lam=lam,
                mu=mu,
                eta=eta,
                beta=beta,
                enforce_weight_order=True,
                loading_horizon_mode="shift_guarded",
                gamma_prepos=gamma,
                terminal_load_cutoff=True,
                gp_weight_mode=self.gp_weight_mode,
                hub_weight=self.hub_weight,
                hub_gp=self.hub_gp,
            )
        return CFAParams(
            tau_l=tau_l,
            tau_d=tau_d,
            phi=phi,
            lam=lam,
            mu=mu,
            eta=eta,
            beta=beta,
            enforce_weight_order=True,
        )

    def to_action(self, p: CFAParams) -> np.ndarray:
        """Inverse of :meth:`to_params` (faithful to tune_cfa.params_to_u)."""
        td_idx = min(range(len(self.tau_d_grid)), key=lambda i: abs(self.tau_d_grid[i] - p.tau_d))
        u0 = (td_idx + 0.5) / len(self.tau_d_grid)
        tl_choices = (
            self.tau_l_grid
            if self.hub_mode
            else tuple(t for t in self.tau_l_grid if t >= self.tau_d_grid[td_idx])
        )
        tl_idx = min(range(len(tl_choices)), key=lambda i: abs(tl_choices[i] - p.tau_l))
        u1 = (tl_idx + 0.5) / len(tl_choices)
        u2 = float(np.clip(p.phi, 0.0, 1.0))
        u3 = float(np.clip(math.log(max(p.lam, 0.01) / 0.01) / math.log(30.0), 0.0, 1.0))

        c = p.lam * self.tau_n
        beta_lo = max(0.50, 2.0 * c + 0.05)
        beta_hi = 1.0 - c
        u4 = float(np.clip((p.beta - beta_lo) / max(beta_hi - beta_lo, 1e-6), 0.0, 1.0))
        mu_lo = 0.10
        mu_hi = p.beta - (2.0 * self.eps if self.hub_mode else self.eps)
        u5 = float(np.clip((p.mu - mu_lo) / max(mu_hi - mu_lo, 1e-6), 0.0, 1.0))
        eta_lo = self.eps
        eta_hi = min(p.mu, p.beta - c - self.eps)
        u6 = float(np.clip((p.eta - eta_lo) / max(eta_hi - eta_lo, 1e-6), 0.0, 1.0))

        if self.hub_mode:
            gamma_lo = p.mu + self.eps
            gamma_hi = p.beta - self.eps
            u7 = float(
                np.clip((p.gamma_prepos - gamma_lo) / max(gamma_hi - gamma_lo, 1e-6), 0.0, 1.0)
            )
            return np.array([u0, u1, u2, u3, u4, u5, u6, u7], dtype=np.float64)
        return np.array([u0, u1, u2, u3, u4, u5, u6], dtype=np.float64)

    # ------------------------------------------------------------ description
    def describe(self) -> list[DimInfo]:
        names = ["tau_d", "tau_l", "phi", "lam", "beta", "mu", "eta"]
        descs = [
            "Window for computing destination shortage U_i (min). Grid snaps.",
            "Window for computing pick-up surplus E_i (min). Grid snaps.",
            "Max en-route collection time as a fraction of arc travel time.",
            "Time cost weight (bikes/min); log-scaled on [0.01, 0.30].",
            "Destination immediate-shortage relief weight (highest priority).",
            "Marginal value of retaining a loaded bike on the vehicle.",
            "Marginal value of freeing slots to collect at a surplus site.",
        ]
        if self.hub_mode:
            names.append("gamma_prepos")
            descs.append("Cross-shift pre-positioning weight (mu < gamma < beta).")
        infos = []
        for i, (n, d) in enumerate(zip(names, descs)):
            infos.append(DimInfo(name=n, low=0.0, high=1.0, kind="continuous", description=d))
        # annotate discrete dims for the docs
        infos[0] = DimInfo("tau_d", 0.0, 1.0, "discrete_grid", descs[0])
        infos[1] = DimInfo("tau_l", 0.0, 1.0, "discrete_grid", descs[1])
        return infos

    def metadata(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "dim": self.dim,
            "tau_n": self.tau_n,
            "gp_weight_mode": self.gp_weight_mode,
            "hub_weight": self.hub_weight,
            "hub_gp": self.hub_gp,
            "dims": [d.__dict__ for d in self.describe()],
        }
