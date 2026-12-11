#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bike_forecast/metrics.py
==============
Three numbers, and why those three.

**Poisson deviance per observation** is the primary one.  It is the proper
scoring rule for a count -- the loss the model is actually fitted against, up to
a constant -- so it cannot be gamed by pushing predictions toward the mean the
way MAE can on a panel that is mostly zeros.  Its unit is "nats per unit-slot",
which is not intuitive, hence the other two.

**MAE** is the number an operator can read: bikes wrong per unit-slot.  It is
reported beside the deviance rather than instead of it because it is not a
proper scoring rule, and a model tuned on it alone learns to under-predict the
big slots.

**Calibration** `sum(pred) / sum(obs)` says whether the forecast is
systematically high or low.  Deviance cannot answer that: a model that is 10%
low everywhere and a model that is right on average can have the same deviance
when the errors are spread differently.  A dispatcher acts on the total, so the
total's bias is worth a column of its own.

That is three, and there is no fourth.  RMSE, R², MAPE and per-segment breakdowns
all live in the earlier pipeline's report; none of them decide anything here,
and MAPE is undefined on the 45% of rows that are zero anyway.

Every number is reported at two aggregations -- per row (the model's own unit)
and per entity-day (the unit a decision is made on).  That is the same three
statistics twice, not six, and the two are not interchangeable: a per-row
deviance on 45%-zero data is set by how small the smallest predictions are,
while the entity-day figure is set by the mornings that went wrong.
"""

from __future__ import annotations

import numpy as np

#: A prediction is floored here before `log` -- it keeps a zero prediction from
#: turning the deviance into `inf`, and it is small enough that it cannot move
#: an entity-day total.
MIN_MU = 1e-9
#: Guards `sum(obs)` in the calibration ratio when everything observed is zero.
EPS = 1e-12


def poisson_deviance_rows(y, mu) -> np.ndarray:
    """Per-row deviance, ``2 * (y*log(y/mu) - (y - mu))``.

    The `y > 0` term is computed only where it is defined.  `np.where` would
    evaluate both branches and compute `0 * log(0) = nan` on every zero row.
    """
    y = np.asarray(y, float)
    mu = np.clip(np.asarray(mu, float), MIN_MU, None)
    term = np.zeros_like(y)
    nz = y > 0
    term[nz] = y[nz] * np.log(y[nz] / mu[nz])
    return 2.0 * (term - (y - mu))


def poisson_deviance(y, mu) -> float:
    return float(np.mean(poisson_deviance_rows(y, mu)))


def summary(y, mu) -> dict:
    """The three statistics, for one set of rows."""
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    return {
        "n": int(len(y)),
        "poisson_deviance": poisson_deviance(y, mu),
        "mae": float(np.mean(np.abs(mu - y))),
        "calibration": float(mu.sum() / max(y.sum(), EPS)),
    }


def aggregate(frame, key: list[str], y: str = "actual", pred: str = "pred"):
    """Sum rows into entity-days and score the totals.

    `key` includes the date: `["gp_id", "date"]` sums eight GP slots, while
    `["entity", "date"]` preserves the already-daily Arc rows. Grouping only
    by arc identity would instead sum the entire validation window.
    """
    g = frame.groupby(key, as_index=False).agg(actual=(y, "sum"), pred=(pred, "sum"))
    return g, summary(g.actual, g.pred)
