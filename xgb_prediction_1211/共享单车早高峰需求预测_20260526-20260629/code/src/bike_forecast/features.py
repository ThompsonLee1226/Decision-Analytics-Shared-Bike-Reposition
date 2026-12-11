"""Feature transforms shared by fitting and saved-model inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import calendar as cal

CHANNELS = ("departures", "arrivals")
OFFSET_FLOOR = 1e-3
MIN_FIT_DAYS = 4
TREND_POWER = 2.0
RIDGE_KAPPA = 1.0
GP_FEATURES = ("slot", "is_raining")


class PoissonTrend:
    """Poisson regression on daily totals with a known baseline multiplier.

    The published forecasts use T(t) = sqrt(1 + 2 * (b0 + b1 * u)), where u
    is the centered calendar-day index. The slope penalty scales with the
    Fisher information. A saved trend can transform new dates without fitting.
    """

    MAX_ITERATIONS = 100
    TOLERANCE = 1e-10
    MAX_ABS_COEFFICIENT = 50.0
    MAX_DEGREE = 2

    def __init__(self) -> None:
        self.w0: pd.Timestamp | None = None
        self.t_mean: float = 0.0
        self.t_end: float = 0.0
        self.degree: int = 1
        self.coef: np.ndarray = np.zeros(2)
        self.cov: np.ndarray | None = None
        self.n_days: int = 0
        self.iterations: int = 0
        self.converged: bool = False
        self.total: float = 0.0
        #: Ridge on the slope only.  `ridge` is dimensionless (multiples of the
        #: data's own information about `b1`); `penalty` is that in likelihood
        #: units.  `information` is the unpenalised `I11` at the MLE.
        self.ridge: float = 0.0
        self.penalty: float = 0.0
        self.information: float = 0.0
        #: Box-Cox power of the multiplicative trend; 0 = log link.
        self.power: float = 0.0

    @property
    def b0(self) -> float:
        return float(self.coef[0])

    @property
    def b1(self) -> float:
        return float(self.coef[1])

    def _design(self, u: np.ndarray) -> np.ndarray:
        return np.column_stack([u ** k for k in range(self.degree + 1)])

    def _multiplier(self, eta: np.ndarray) -> np.ndarray:
        """T(eta): exp for power 0, the inverse Box-Cox transform otherwise."""
        if self.power == 0.0:
            return np.exp(eta)
        base = 1.0 + self.power * eta
        if (base <= 0.0).any():
            raise FloatingPointError(
                "the power-link trend reached a non-positive base; the window "
                "cannot support this power that far out")
        return np.power(base, 1.0 / self.power)

    def _newton(self, U: np.ndarray, observed: np.ndarray, weight: np.ndarray,
                penalty: float = 0.0) -> tuple[np.ndarray, np.ndarray, int]:
        """Penalised Newton on `y log(mu) - mu`, with `penalty/2 * b1**2` added.

        The penalty sits on `b1` *only*: `b0` is the level and shrinking it would
        bias total volume; `b2` does not exist in the shipped model and is
        rejected by `fit` when `ridge > 0`.  Its scale is the caller's business
        (`fit` passes `ridge * I11`).
        """
        b = np.zeros(U.shape[1])
        for iteration in range(1, self.MAX_ITERATIONS + 1):
            mu = weight * np.exp(U @ b)
            if not np.isfinite(mu).all():
                raise FloatingPointError("trend likelihood became non-finite")
            gradient = U.T @ (observed - mu)
            hessian = U.T @ (U * mu[:, None])
            if penalty:
                gradient = gradient.copy()
                gradient[1] -= penalty * b[1]
                hessian = hessian.copy()
                hessian[1, 1] += penalty
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError as exc:
                raise ValueError("trend information matrix is singular") from exc
            b = b + step
            if not np.isfinite(b).all():
                raise FloatingPointError("trend coefficients became non-finite")
            if np.max(np.abs(b)) > self.MAX_ABS_COEFFICIENT:
                raise FloatingPointError(
                    "trend diverged; the window cannot support an exponential line")
            if np.max(np.abs(step)) < self.TOLERANCE:
                break
        else:
            raise RuntimeError(
                f"Poisson trend did not converge in {self.MAX_ITERATIONS} Newton steps")
        mu = weight * np.exp(U @ b)
        hessian = U.T @ (U * mu[:, None])
        if penalty:
            hessian = hessian.copy()
            hessian[1, 1] += penalty
        return b, hessian, iteration

    def _irls_power(self, U: np.ndarray, observed: np.ndarray, weight: np.ndarray,
                    penalty: float = 0.0) -> tuple[np.ndarray, np.ndarray, int]:
        """Penalised IRLS for the power link mu = E * (1 + p*eta)**(1/p).

        Standard GLM working response: z = eta + (y - mu) / (dmu/deta) and
        w = (dmu/deta)**2 / V(mu).  With V(mu) = mu (Poisson) that is the same
        Fisher scoring the log link uses, only with a different derivative.
        """
        b = np.zeros(U.shape[1])
        for iteration in range(1, self.MAX_ITERATIONS + 1):
            eta = U @ b
            base = 1.0 + self.power * eta
            if (base <= 1e-12).any():
                raise FloatingPointError(
                    "power-link trend left the positive domain; the window "
                    "cannot support this power")
            T = np.power(base, 1.0 / self.power)
            mu = weight * T
            dmu = weight * np.power(T, 1.0 - self.power)   # d mu / d eta
            z = eta + (observed - mu) / np.maximum(dmu, 1e-12)
            w = np.power(dmu, 2) / np.maximum(mu, 1e-12)
            if not np.isfinite(w).all() or (w <= 0).any():
                raise FloatingPointError("power-link weights are not positive")
            gradient = U.T @ (w * (z - eta))
            hessian = U.T @ (U * w[:, None])
            if penalty:
                gradient = gradient.copy()
                gradient[1] -= penalty * b[1]
                hessian = hessian.copy()
                hessian[1, 1] += penalty
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError as exc:
                raise ValueError("trend information matrix is singular") from exc
            b = b + step
            if not np.isfinite(b).all():
                raise FloatingPointError("trend coefficients became non-finite")
            if np.max(np.abs(b)) > self.MAX_ABS_COEFFICIENT:
                raise FloatingPointError(
                    "trend diverged; the window cannot support this trend")
            if np.max(np.abs(step)) < self.TOLERANCE:
                break
        else:
            raise RuntimeError(
                f"Poisson trend did not converge in {self.MAX_ITERATIONS} IRLS steps")
        eta = U @ b
        base = 1.0 + self.power * eta
        T = np.power(base, 1.0 / self.power)
        mu = weight * T
        dmu = weight * np.power(T, 1.0 - self.power)
        w = np.power(dmu, 2) / np.maximum(mu, 1e-12)
        hessian = U.T @ (U * w[:, None])
        if penalty:
            hessian = hessian.copy()
            hessian[1, 1] += penalty
        return b, hessian, iteration

    def fit(self, totals: pd.Series, exposure: pd.Series,
            degree: int = 1, ridge: float = 0.0,
            power: float = 0.0) -> "PoissonTrend":
        """Fit by penalised maximum likelihood.

        `ridge = kappa` adds `kappa * I11 * b1**2 / 2` to the negative
        log-likelihood, where `I11` is the unpenalised information about the
        slope.  Both the curvature of the likelihood and the penalty scale with
        `I11`, so the **relative** shrinkage is constant, `b1* ~ b1 / (1 + kappa)`,
        whatever the window length; what changes with the window is only how much
        that shrinkage is worth (see the bias-variance note below).

        `kappa = 1` puts as much information in the prior as the whole sample
        carries -- Zellner's (1986) g-prior with g = 1.  It is **not** the
        unit-information prior (Kass & Wasserman 1995): that one gives the prior
        the information of a single observation, i.e. `kappa = 1 / n_days`, which
        on 15-43 days shrinks the slope by only 2-6%.  `kappa = 1` is therefore a
        declared modelling choice, not a theorem; `kappa = 0` is the plain MLE.
        """
        if int(degree) < 1 or int(degree) > self.MAX_DEGREE:
            raise ValueError(f"degree must be 1 or {self.MAX_DEGREE}, got {degree!r}")
        if ridge < 0:
            raise ValueError(f"ridge must be non-negative, got {ridge!r}")
        if power < 0:
            raise ValueError(f"power must be non-negative, got {power!r}")
        if power != 0.0 and int(degree) > 1:
            raise NotImplementedError("power is implemented for the linear trend only")
        self.power = float(power)
        if ridge > 0 and int(degree) > 1:
            # The penalty is on `b1` alone.  A quadratic would leave `b2` -- the
            # least identified coefficient, and the one multiplied by h**2 in a
            # forecast -- completely unshrunk.  Refuse rather than half-penalise.
            raise NotImplementedError(
                "ridge is defined for the linear trend only; a penalised "
                "quadratic would need its own penalty on b2")
        self.degree = int(degree)
        self.ridge = float(ridge)
        y = pd.Series(totals, dtype=float).sort_index()
        if not isinstance(y.index, pd.DatetimeIndex):
            raise TypeError("daily totals must be indexed by date")
        e = pd.Series(exposure, dtype=float).reindex(y.index)
        if not np.isfinite(e.to_numpy()).all() or e.isna().any():
            raise ValueError("exposure has missing or non-finite days")
        if (e <= 0).any():
            raise ValueError("exposure must be strictly positive")
        if not np.isfinite(y.to_numpy()).all() or (y < 0).any():
            raise ValueError("daily totals must be finite and non-negative")
        need = max(MIN_FIT_DAYS, self.degree + 3)
        if len(y) < need:
            raise ValueError(f"{len(y)} days cannot support a degree-{self.degree} "
                             f"trend; need {need}")
        if float(y.sum()) <= 0:
            # Not a silent zero slope: with no demand there is nothing to
            # identify a level, let alone a slope.
            raise ValueError("no demand in the training window; the trend is not identifiable")

        self.n_days = int(len(y))
        self.total = float(y.sum())
        self.w0 = pd.Timestamp(y.index.min())
        t = (y.index - self.w0).days.to_numpy(float)
        if np.ptp(t) == 0:
            raise ValueError("a single date cannot identify a slope")
        self.t_mean = float(t.mean())
        self.t_end = float(t.max())
        u = t - self.t_mean
        U = self._design(u)
        observed = y.to_numpy(float)
        weight = e.to_numpy(float)

        # Plain MLE first: it gives both the starting point for the penalised
        # solve and the information the penalty is scaled by.
        solver = self._newton if self.power == 0.0 else self._irls_power
        b, hessian, iteration = solver(U, observed, weight)
        self.information = float(hessian[1, 1]) if len(b) > 1 else 0.0
        self.penalty = float(self.ridge) * self.information
        if self.penalty > 0:
            b, hessian, iteration = solver(U, observed, weight, self.penalty)

        self.coef = b
        self.iterations = iteration
        self.converged = True
        self.cov = np.linalg.inv(hessian)
        return self

    def _offset(self, dates) -> np.ndarray:
        if self.w0 is None:
            raise ValueError("PoissonTrend is not fitted; call fit() or from_state()")
        t = (pd.DatetimeIndex(pd.to_datetime(pd.Series(dates))) - self.w0).days.to_numpy(float)
        return t - self.t_mean

    def transform(self, dates, damping: float = 1.0) -> np.ndarray:
        """Fitted level, optionally with a damped **linear** trend outside the window.

        `damping = 1` is the plain maximum-likelihood line.  `damping = phi < 1`
        (Gardner & McKenzie 1985, the damped-trend family) makes the `h` days
        past the last training day contribute `b1 * sum_{k<=h} phi^k` instead of
        `b1 * h`, saturating at about `phi / (1 - phi)` days.

        Damping is a sensitivity knob, **not** estimated: it acts only outside
        the fitted window, so the likelihood on training data is identical for
        every `phi` and no amount of data can choose one.  Nothing in this
        pipeline sets it; a caller that wants it has to supply and defend it.
        """
        if not 0.0 < damping <= 1.0:
            raise ValueError(f"damping must be in (0, 1], got {damping!r}")
        if damping != 1.0 and (self.degree != 1 or self.power != 0.0):
            raise ValueError("damping is only defined for the linear log trend")
        u = self._offset(dates)
        if damping == 1.0:
            eta = self._design(u) @ self.coef
        else:
            t = u + self.t_mean
            horizon = np.maximum(t - self.t_end, 0.0)
            extra = self.b1 * damping * (1.0 - damping ** horizon) / (1.0 - damping)
            eta = self.b0 + self.b1 * np.minimum(u, self.t_end - self.t_mean) + extra
        out = self._multiplier(eta)
        if not np.isfinite(out).all():
            raise FloatingPointError("trend index is not finite")
        return out

    def state(self) -> dict:
        return {"w0": str(self.w0.date()) if self.w0 is not None else None,
                "t_mean": self.t_mean, "t_end": self.t_end,
                "degree": int(self.degree),
                "coef": [float(c) for c in self.coef],
                "cov": np.asarray(self.cov, float).tolist() if self.cov is not None else None,
                "n_days": self.n_days, "iterations": self.iterations,
                "converged": self.converged, "total": self.total,
                "ridge": float(self.ridge), "penalty": float(self.penalty),
                "information": float(self.information),
                "power": float(self.power)}

    @classmethod
    def from_state(cls, state: dict) -> "PoissonTrend":
        out = cls()
        out.w0 = pd.Timestamp(state["w0"]) if state.get("w0") else None
        out.t_mean = float(state.get("t_mean", 0.0))
        out.t_end = float(state.get("t_end", 0.0))
        out.degree = int(state.get("degree", 1))
        if state.get("coef") is not None:
            out.coef = np.asarray(state["coef"], float)
        elif "b0" in state and "b1" in state:
            # v2 files written before the polynomial was generalised.
            out.coef = np.asarray([state["b0"], state["b1"]], float)
            out.degree = 1
        else:
            raise ValueError("Saved Poisson trend is missing its coefficients.")
        if out.coef.shape != (out.degree + 1,) or not np.isfinite(out.coef).all():
            raise ValueError("Saved Poisson trend coefficients have an invalid shape or value.")
        cov = state.get("cov")
        out.cov = np.asarray(cov, float) if cov is not None else None
        out.n_days = int(state.get("n_days", 0))
        out.iterations = int(state.get("iterations", 0))
        out.converged = bool(state.get("converged", False))
        out.total = float(state.get("total", 0.0))
        out.ridge = float(state.get("ridge", 0.0))
        out.penalty = float(state.get("penalty", 0.0))
        out.information = float(state.get("information", 0.0))
        out.power = float(state.get("power", 0.0))
        if out.w0 is None:
            raise ValueError("saved Poisson trend has no w0; cannot transform")
        return out


class RainTable:
    """Hourly precipitation converted to a flag for each half-hour start."""

    def __init__(self) -> None:
        self.hourly: pd.DataFrame | None = None

    def fit(self, path: str | Path) -> "RainTable":
        w = pd.read_csv(path, parse_dates=["time"])
        col = "precipitation" if "precipitation" in w.columns else "rain"
        self.hourly = pd.DataFrame({"time": w["time"].dt.floor("h"),
                                    "rain": (w[col].to_numpy(float) > 0).astype("int8")})
        self.hourly = self.hourly.groupby("time").rain.max()
        return self

    def lookup(self, times) -> np.ndarray:
        """Look up precipitation in the previous completed hour."""
        if self.hourly is None:
            raise ValueError("Load or fit the hourly weather table before use.")
        stamps = pd.DatetimeIndex(times).floor("h")
        values = self.hourly.reindex(stamps)
        missing = values.index[values.isna()]
        if len(missing):
            shown = ", ".join(str(t) for t in missing[:5])
            raise KeyError(
                f"weather table has no row for {len(missing)} requested hour(s), "
                f"e.g. {shown}; fill the weather file or drop `is_raining`")
        return values.to_numpy(dtype=float)

    def slot_flag(self, dates: pd.Series, slots: pd.Series) -> np.ndarray:
        """Rain in the last hour that closed before the slot starts.

        Open-Meteo's hourly value at `t` is the total over the hour *ending* at
        `t`, so flooring the slot's start time to the hour reads the hour that
        just finished -- no extra lag is needed, and adding one would silently
        reach an hour further back on the slots that start on the hour.

        Averaging two hours of rainfall would invent a rate that was never
        measured, and a flag cannot be averaged at all.
        """
        return self.lookup(cal.slot_start(dates, slots))

    def state(self) -> dict:
        return {"hours": int(len(self.hourly)) if self.hourly is not None else 0,
                "hourly": ({str(k): int(v) for k, v in self.hourly.items()}
                           if self.hourly is not None else {})}

    @classmethod
    def from_state(cls, state: dict) -> "RainTable":
        """Rebuild the hour->flag series a saved model was trained against."""
        hourly = state.get("hourly") or {}
        if not hourly:
            raise ValueError("saved rain state carries no hourly flags")
        out = cls()
        out.hourly = pd.Series({pd.Timestamp(k): int(v) for k, v in hourly.items()}
                               ).sort_index()
        return out


def fit_daily_trend(y: pd.Series, exposure: pd.Series) -> PoissonTrend:
    return PoissonTrend().fit(y, exposure, ridge=RIDGE_KAPPA, power=TREND_POWER)


def gp_features(slots: pd.Series, rain: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"slot": slots.to_numpy(float), "is_raining": rain})


def gp_margin(dates: pd.Series, offset: np.ndarray, trend: PoissonTrend) -> np.ndarray:
    baseline = offset * trend.transform(dates)
    return np.log(np.maximum(baseline, OFFSET_FLOOR))
