#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bike_forecast/calendar.py
===============
The study calendar: 57 working days, 8 half-hour slots.

Weekdays only
-------------
The panel keeps **working days and nothing else**.  Weekends and statutory
holidays are dropped, not labelled, because the decision this model feeds --
how many bikes to move before the morning peak -- is made on working days, and
keeping two day types in a 57-day window buys a second regime at the cost of
half the sample.  That is a deliberate narrowing: the model says nothing about
Saturdays, and `docs`/README state it rather than leaving a reader to infer it.

A working day here is the HW7 package's own definition, and it is not
`Mon-Fri`:

    Mon-Fri, minus the four weekday statutory holidays,
    plus one make-up Saturday (调休).

That comes to exactly 57 days on 2026-03-02..2026-05-22, which is the window
`GP逐日半小时借还量.csv` covers.  The makeup Saturday is real demand on a
weekday rhythm and dropping it would lose a day that behaves like a Friday.

Why the slots are a fixed list
------------------------------
The horizon is 06:30-10:30, eight half-hours, and the HW7 package already
aggregates on exactly that grid.  `SLOTS` is stored rather than computed so a
reader can compare it against `GP半小时借还量.csv`'s `slot` column by eye.
"""

from __future__ import annotations

import pandas as pd

#: 2026 statutory holidays that fall inside the observation window.
HOLIDAYS = (
    "2026-04-04", "2026-04-05", "2026-04-06",
    "2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04", "2026-05-05",
)
#: 调休 — a Saturday that runs on a working-day rhythm.
MAKEUP = ("2026-05-09",)

#: Slot start times, in order.  Index 0 is 06:30, index 7 is 10:00.
SLOTS = ("06:30", "07:00", "07:30", "08:00", "08:30", "09:00", "09:30", "10:00")
SLOT_INDEX = {s: i for i, s in enumerate(SLOTS)}
#: Minutes past midnight of the first slot and of the horizon's end (half-open).
HORIZON_START_MIN = 6 * 60 + 30
HORIZON_END_MIN = 10 * 60 + 30
SLOT_MINUTES = 30

N_SLOTS = len(SLOTS)


def slot_of(minutes: pd.Series) -> pd.Series:
    """Map minutes-past-midnight to a slot index, NaN outside the horizon.

    Half-open: 10:30:00 itself belongs to the next horizon, not to slot 7.
    A float result is used on purpose so `isna()` marks the excluded rows.
    """
    idx = (minutes - HORIZON_START_MIN) // SLOT_MINUTES
    inside = (minutes >= HORIZON_START_MIN) & (minutes < HORIZON_END_MIN)
    return idx.where(inside)


def slot_start(dates, slots, lag_minutes: int = 0) -> pd.DatetimeIndex:
    """Absolute timestamp of each slot's start, optionally shifted earlier.

    The one place the 06:30 anchor, the 30-minute step and the "look backwards"
    shift are written.  A weather read must use `lag_minutes` because a forecast
    issued at the slot's start cannot know what happens inside the slot; a
    trend or a calendar read uses 0.  Training and the loader both call this, so
    the shift cannot drift between them.
    """
    minutes = (HORIZON_START_MIN + pd.Series(slots).to_numpy(float) * SLOT_MINUTES
               - float(lag_minutes))
    stamps = pd.to_datetime(pd.Series(dates).to_numpy()) + pd.to_timedelta(minutes, unit="m")
    return pd.DatetimeIndex(stamps)


def workdays(start: str, end: str) -> pd.DatetimeIndex:
    """Working days in ``[start, end]``, inclusive.

    `Mon-Fri minus holidays plus makeup`.  A holiday that falls on a Saturday
    is already excluded by the weekday rule; listing it again is harmless and
    keeps `HOLIDAYS` a plain transcription of the State Council notice.
    """
    days = pd.date_range(start, end, freq="D")
    weekday = days.dayofweek < 5
    keep = weekday & ~days.isin(pd.to_datetime(list(HOLIDAYS)))
    makeup = days.isin(pd.to_datetime(list(MAKEUP)))
    return days[keep | makeup]


def dow_of(dates: pd.Series) -> pd.Series:
    """Day of week, with a make-up Saturday encoded as the working Friday.

    The makeup day is the only non-Mon-Fri date in the calendar, and it runs at
    Friday's volume, so encoding it as Saturday would give the trees a category
    with exactly one member that behaves like another one.  Friday (4) is the
    nearest working neighbour and the measured difference between choosing
    Thursday or Friday is 0.01% on the earlier panel.
    """
    d = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    dow = d.dt.dayofweek.astype("int64")
    return dow.where(~d.isin(pd.to_datetime(list(MAKEUP))), 4)
