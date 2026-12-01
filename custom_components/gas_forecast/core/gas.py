# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Paul Owen
"""Daily gas forecast: candidate models, rolling-origin scoring and model choice."""
import datetime as dt
import math
from dataclasses import dataclass

from .model import Day, Model

# The slope is the house's heat loss, which carries over between winters (winter 25/26: 4.8 kWh per degree-day,
# or 4.2 + 0.07 per degree-day² with the curve); the level (a, base) is learned afresh each season.
PRIOR = {'a': (1.5, 3.0), 'b': (4.8, 1.0)}
PRIOR_HEATING = {'a': (0.0, 1.0), 'b': (4.8, 1.0)}
PRIOR_CURVE = {'a': (1.5, 3.0), 'b': (4.2, 1.0), 'q': (0.07, 0.04)}
# wind term per degree-day at double the usual wind: 2025/26 and 2026/27 both fit about +0.3..+1 kWh
PRIOR_WIND = {**PRIOR_CURVE, 'c': (0.0, 0.5)}
MEMORY_DAYS = 1.0  # time constant of the outdoor temperature's fading memory
LOOKBACK = 6       # days in the weighted temperature
BASELINE_DAYS = 14   # non-heating gas (hot water, hob) averaged over this many split days
FIRST_HEATING_KWH = 5.0  # the card rule: fit from the first day of the window at or above this
COLD_OFF_T2 = 12.0       # a cold day with no heating at all is an away day or missing data
OPEN_MINUTES = 15        # open this long while heating is wanted and the thermostat (by the kitchen/hall door) feels it
DRIFT_TAU = 10.0         # days: how fast the level correction forgets; 2023-26 replay: seasonal bias ~0, MAE flat
DRIFT_DAYS = 14


def make(name: str) -> Model:
    if name == 'ols15':
        return Model(window=30)
    if name == 'change_point':
        return Model(fit_base=True, window=30)
    if name == 'bayes':
        return Model(fit_base=True, window=None, half_life=21, prior=PRIOR)
    if name == 'bayes_heating':
        return Model(fit_base=True, window=None, half_life=21, prior=PRIOR_HEATING)
    if name == 'bayes_curve':
        return Model(fit_base=True, window=None, half_life=21, prior=PRIOR_CURVE, curve=True)
    if name == 'curve_wind':
        return Model(fit_base=True, window=None, half_life=21, prior=PRIOR_WIND, curve=True, wind=True)
    raise ValueError(name)


CANDIDATES = ('ols15', 'change_point', 'bayes', 'bayes_heating', 'bayes_curve', 'curve_wind')


@dataclass
class Rec:
    gas: float | None       # kWh
    t: float | None         # daily mean outdoor temperature, °C
    excluded: bool = False  # away, heating off or windows open: not fitted, not scored
    wind: float | None = None


def season_start(d: dt.date) -> dt.date:
    """Heating seasons start on 1 September."""
    return dt.date(d.year if d.month >= 9 else d.year - 1, 9, 1)


def build(gas: dict, temp: dict, heat_hours: dict | None, away: dict | None,
          away_minutes: int = 360, wind: dict | None = None, opened: dict | None = None) -> dict[dt.date, Rec]:
    recs = {}
    for k in sorted(set(gas) | set(temp)):
        r = Rec(gas.get(k), temp.get(k), wind=(wind or {}).get(k))
        prev = temp.get(k - dt.timedelta(days=1))
        if away and away.get(k, 0) >= away_minutes:
            r.excluded = True
        elif opened and opened.get(k, 0) >= OPEN_MINUTES:
            r.excluded = True
        elif heat_hours is not None and k in heat_hours and heat_hours[k] == 0 and r.t is not None \
                and prev is not None and (r.t + prev) / 2 < COLD_OFF_T2:
            r.excluded = True
        recs[k] = r
    return recs


def weighted(temps: list[float | None]) -> float | None:
    """Outdoor temperature with a fading memory, from daily means newest first (today, yesterday, ...).

    Weights fall by e per MEMORY_DAYS. Today and yesterday are needed; older missing days are skipped.
    """
    if len(temps) < 2 or temps[0] is None or temps[1] is None:
        return None
    pairs = [(math.exp(-i / MEMORY_DAYS), t) for i, t in enumerate(temps[:LOOKBACK]) if t is not None]
    return sum(w * t for w, t in pairs) / sum(w for w, _ in pairs)


def temp_of(recs: dict, k: dt.date, temps: dict | None = None) -> float | None:
    """Weighted outdoor temperature for day k; `temps` overrides recorded ones (forecasts)."""
    def t(d):
        if temps and d in temps:
            return temps[d]
        r = recs.get(d)
        return r.t if r else None
    return weighted([t(k - dt.timedelta(days=i)) for i in range(LOOKBACK)])


def training(recs: dict, name: str, day: dt.date) -> list[Day]:
    """Season days before `day`, aged relative to it."""
    out = []
    for k in sorted(recs):
        if not season_start(day) <= k < day:
            continue
        r, temp = recs[k], temp_of(recs, k)
        if temp is None:
            continue
        out.append(Day(gas=None if r.excluded else r.gas, temp=temp, age=(day - k).days, wind=r.wind))
    if name == 'ols15':
        out = [d for d in out if d.age <= 30]
        hot = [d.age for d in out if d.gas is not None and d.gas >= FIRST_HEATING_KWH]
        if hot:
            out = [d for d in out if d.age <= max(hot)]
    return out


def reliable(split_day: dict | None) -> bool:
    return bool(split_day) and split_day.get('reliable', False)


def weather_heating(split_day: dict) -> float:
    """Heating gas less boost: the part the weather drives."""
    return split_day['heating'] - split_day.get('boost_heating', 0.0)


def heating_recs(recs: dict, splits: dict) -> dict[dt.date, Rec]:
    """Weather-driven heating gas on days with a reliable split; other days are left out."""
    return {k: Rec(weather_heating(splits[k]) if reliable(splits.get(k)) else None, r.t, r.excluded, r.wind)
            for k, r in recs.items()}


def baseline(splits: dict, day: dt.date) -> float | None:
    """The usual gas the weather doesn't drive (hot water, hob, boost): mean of the last BASELINE_DAYS split days."""
    days = [splits[k]['gas'] - weather_heating(splits[k]) for k in sorted(splits, reverse=True)
            if k < day and reliable(splits[k])][:BASELINE_DAYS]
    return sum(days) / len(days) if len(days) >= 3 else None


def target_error(recs: dict, splits: dict, k: dt.date, forecast: float) -> float | None:
    """Heating gas (less boost) minus the forecast's heating part on days with a reliable split, else total gas
    minus the forecast; None for days that aren't scored. Hot water, cooking and boost are the household's, not the
    weather's."""
    r = recs.get(k)
    if not r or r.excluded or r.gas is None:
        return None
    s, base = splits.get(k), baseline(splits, k)
    if reliable(s) and base is not None:
        return weather_heating(s) - (forecast - base)
    return r.gas - forecast


def drift(residuals: dict[dt.date, float], day: dt.date, splits: dict | None = None) -> float:
    """Level correction for `day`: recent residuals weighted by exp(-age / DRIFT_TAU). Boost days are left out:
    boost is a choice, not the house."""
    pairs = [(v, (day - k).days) for k, v in residuals.items() if 1 <= (day - k).days <= DRIFT_DAYS
             and not (splits and splits.get(k, {}).get('boost_heating', 0.0) > 0.1)]
    if not pairs:
        return 0.0
    w = [math.exp(-age / DRIFT_TAU) for _, age in pairs]
    return sum(wi * v for wi, (v, _) in zip(w, pairs)) / sum(w)


def fitted(recs: dict, name: str, day: dt.date, splits: dict | None = None) -> Model | None:
    m = make(name)
    if name == 'bayes_heating':
        base = baseline(splits or {}, day)
        if base is None or not m.fit(training(heating_recs(recs, splits), name, day)):
            return None
        m.offset = base
        return m
    return m if m.fit(training(recs, name, day)) else None


def proxy_forecasts(recs: dict, name: str, start: dt.date, end: dt.date,
                    splits: dict | None = None) -> dict[dt.date, float]:
    """Rolling origin: fit on days before D, forecast D with D's observed weather (raw, before the drift)."""
    out = {}
    k = start
    while k <= end:
        r, temp = recs.get(k), temp_of(recs, k)
        if r and temp is not None:
            m = fitted(recs, name, k, splits)
            if m:
                out[k] = m.predict(temp, r.wind)
        k += dt.timedelta(days=1)
    return out


def residuals(recs: dict, raw: dict[dt.date, float], splits: dict) -> dict[dt.date, float]:
    return {k: e for k, f in raw.items() if (e := target_error(recs, splits, k, f)) is not None}


def drifted(recs: dict, raw: dict[dt.date, float], splits: dict) -> dict[dt.date, float]:
    """Raw proxies plus each day's drift from the residuals before it."""
    res = residuals(recs, raw, splits)
    return {k: f + drift(res, k, splits) for k, f in raw.items()}


def errors(recs: dict, issued: dict[dt.date, float], today: dt.date, days: int,
           splits: dict | None = None) -> list[float]:
    """Actual minus forecast (heating-only where split) for scored days in the last `days` before today."""
    out = []
    for k, f in issued.items():
        if today - dt.timedelta(days=days) <= k < today and (e := target_error(recs, splits or {}, k, f)) is not None:
            out.append(e)
    return out


def mae(errs: list[float]) -> float | None:
    return sum(abs(e) for e in errs) / len(errs) if errs else None


def choose(scores: dict[str, dict], current: str | None, min_days: int = 14, margin: float = 0.05) -> str:
    """Lowest 28-day MAE on observed weather wins (every candidate measured alike); the current model is kept unless
    beaten by `margin`."""
    ok = {n: s['model28'] for n, s in scores.items() if s['model28'] is not None and s['model_days28'] >= min_days}
    if not ok:
        return current or 'bayes'
    best = min(ok, key=ok.get)
    if current in ok and ok[best] > ok[current] * (1 - margin):
        return current
    return best
