"""Policy evaluation on independent paired-future banks, and cohort-level inference.

Units: one eligible test history contributes its mean over the evaluation
bank; histories are weighted equally; a cohort (complete retraining +
evaluation) is the inferential unit.  Lower duration is better.  Contrasts are
first minus second, so negative favours the first policy.
"""
from __future__ import annotations

import math

import numpy as np


def order_desc(score, tie):
    """Indices sorted by decreasing score; ties broken by a pre-drawn random key."""
    return np.lexsort((tie, -np.asarray(score, float)))


def frontier(order, y0, y1, dose):
    """Outcome-exposure frontier of a ranking. Entry K = treat the first K of
    `order`.  Returns dict of arrays of length N+1 (per-eligible-history means)."""
    n = len(y0)
    gain = np.concatenate(([0.0], np.cumsum((y0 - y1)[order])))
    d = np.concatenate(([0.0], np.cumsum(dose[order])))
    return {"count": np.arange(n + 1) / n, "dur": (y0.sum() - gain) / n, "dose": d / n}


def at_count(fr, q):
    n = len(fr["dur"]) - 1
    k = int(math.floor(q * n))
    return fr["dur"][k], fr["dose"][k], k / n


def at_dose(fr, target):
    """Duration when the ranking is followed until mean delivered input equals
    `target` (the marginal history is randomised, i.e. linear interpolation).
    Returns (duration, enabled fraction, attained flag)."""
    d = fr["dose"]
    if target >= d[-1]:
        return fr["dur"][-1], 1.0, False
    # dose is nondecreasing; ties (zero-dose recipients) resolved toward more recipients
    k = int(np.searchsorted(d, target, side="right")) - 1
    k = min(max(k, 0), len(d) - 2)
    span = d[k + 1] - d[k]
    w = 0.0 if span <= 0 else (target - d[k]) / span
    dur = fr["dur"][k] + w * (fr["dur"][k + 1] - fr["dur"][k])
    return dur, (k + w) / (len(d) - 1), True


def random_point(y0, y1, dose, q):
    return y0.mean() - q * (y0 - y1).mean(), q * dose.mean()


def best_on_frontier(fr):
    k = int(np.argmin(fr["dur"]))
    return fr["dur"][k], k / (len(fr["dur"]) - 1)


def gate_metrics(sel, P, C, pairs=None, margin=0.25):
    """Metrics of a 0/1 selection among eligible histories.
    P, C: dicts of history means from the evaluation and the independent
    reference bank.  Cross-bank estimators: sign from C, magnitude from P,
    so finite-bank noise does not create positive-part bias."""
    sel = np.asarray(sel, bool)
    n = len(sel)
    tauP, tauC = P["y0"] - P["y1"], C["y0"] - C["y1"]
    out = {"coverage": float(sel.mean()),
           "duration": float(np.where(sel, P["y1"], P["y0"]).mean()),
           "dose": float(np.where(sel, P["dose"], 0.0).mean()),
           "burden": float(np.where(sel, P["burden1"], P["burden0"]).mean()),
           "active_time": float(np.where(sel, P["act1"], P["act0"]).mean()),
           "recurrence": float(np.where(sel, P["recur1"], P["recur0"]).mean()),
           "selected_mean_benefit": float(tauP[sel].mean()) if sel.any() else math.nan,
           # per-eligible-history expected harm delivered / benefit forgone
           "harm": float(np.sum(-tauP[sel & (tauC < 0)]) / n),
           "missed_benefit": float(np.sum(tauP[(~sel) & (tauC > 0)]) / n),
           "selected_harmful_fraction": float(np.mean(tauC[sel] < 0)) if sel.any() else math.nan}
    if pairs is not None and sel.any():
        d = pairs[sel, :, 1, 0].astype(float) - pairs[sel, :, 0, 0].astype(float)   # y1 - y0 on common futures
        out["pair_prolong_frac"] = float(np.mean(d > margin))
        out["pair_shorten_frac"] = float(np.mean(d < -margin))
    return out


# -- inference
def t_interval(x, level=0.95):
    from scipy import stats
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
    tq = float(stats.t.ppf(0.5 + level / 2, n - 1)) if n > 1 else math.nan
    p = float(2 * stats.t.sf(abs(m / se), n - 1)) if n > 1 and se > 0 else math.nan
    return {"n": n, "mean": m, "se": se, "lo": m - tq * se, "hi": m + tq * se, "p_t": p, "level": level}


def signflip_p(x, draws=200000, seed=12345):
    """Two-sided sign-flip randomisation p-value for a paired cohort contrast."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    r = np.random.Generator(np.random.PCG64(seed))
    obs = abs(x.mean())
    hits, done = 0, 0
    while done < draws:
        b = min(20000, draws - done)
        s = r.integers(0, 2, size=(b, len(x))) * 2 - 1
        hits += int(np.sum(np.abs((s * x).mean(axis=1)) >= obs - 1e-15))
        done += b
    return (hits + 1) / (draws + 1)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def tost_margin(x, margin, level=0.95):
    """Equivalence statement: the two-sided `level` interval lies inside +-margin."""
    ci = t_interval(x, level)
    return {**ci, "margin": margin, "within_margin": bool(ci["lo"] > -margin and ci["hi"] < margin)}
