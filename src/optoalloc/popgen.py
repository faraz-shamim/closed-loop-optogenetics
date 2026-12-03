"""Population generation for the Wilson-Cowan task (Kaggle-only).

A population is (stage, cohort, split) x regimes x histories.  Every history
has an unstimulated prefix, a Bernoulli(0.5) assignment and, when eligible
(E+I >= 0.1 at the decision), paired continuations for each requested bank.
Shift conditions reuse every random stream (common random numbers).
"""
from __future__ import annotations

import math

import numpy as np

from . import wc, epi
from .features import f6_vector, ext_vector, F13

SPLITS = {"train": 0, "cal": 1, "test": 2, "ref": 3}
RES = ("dur", "dose", "burden", "active", "recur", "fail", "firstquiet", "sat")


def _chunk(args):
    (sub, base_seed, stage, cohort, split, regimes, H, banks, shift, want_ext) = args
    import numba
    numba.set_num_threads(1)
    if isinstance(shift, dict) and shift.get("model") == "epi":
        return _chunk_epi(args)
    setup = wc.Setup(sub)
    sc = SPLITS[split]
    m = setup.T - setup.n
    scale_n = math.sqrt(setup.h)
    rows, bank_out = [], {b: [] for b, _ in banks}
    for regime in regimes:
        par = wc.draw_parameters(wc.rng_stream(base_seed, wc.S_PARAM, stage, cohort, sc, regime), shift.get("param"))
        na = par[8]
        for hi in range(H):
            idx = (stage, cohort, sc, regime, hi)
            eps = wc.rng_stream(base_seed, wc.S_PRE, *idx).standard_normal((setup.n, 2)) * (na / scale_n)
            pre = wc.history_prefix(setup, par, eps, wc.rng_stream(base_seed, wc.S_PRE_OBS, *idx), shift)
            A = int(wc.rng_stream(base_seed, wc.S_ASSIGN, *idx).integers(0, 2))
            f6 = f6_vector(pre["obs"][-setup.kernel.size:], setup.h)
            ex = ext_vector(pre["fb"], setup.kernel, setup.h) if want_ext else [math.nan] * 7
            rows.append([cohort, sc, regime, hi, pre["E"], pre["I"], float(pre["eligible"]), float(pre["fail"]),
                         float(A), *par.tolist(), *f6, *ex])
            for b, F in banks:
                if not pre["eligible"]:
                    bank_out[b].append(np.full((F, 2, 8), np.nan, dtype=np.float32))
                    continue
                ef = wc.rng_stream(base_seed, wc.S_FUT, *idx, b).standard_normal((F, m, 2)) * (na / scale_n)
                res = wc.history_bank(setup, par, pre, ef, wc.rng_stream(base_seed, wc.S_FUT_OBS, *idx, b), shift)
                bank_out[b].append(res.astype(np.float32))
    return np.asarray(rows, float), {b: np.stack(v) for b, v in bank_out.items()}


def _chunk_epi(args):
    """Epileptor population; `shift` carries the frozen task constants
    {'model':'epi','s_lfp':..,'act_scale':..,'phase':..}.  Columns p_a..p_tauy,p_P,p_Q
    hold [x0, r, Iext2, tau, sig_fast, sig_pop2, burn_samples, 0, 0]; E,I hold x1,z."""
    (sub, base_seed, stage, cohort, split, regimes, H, banks, shift, want_ext) = args
    setup = epi.Setup(sub, shift["s_lfp"], shift["act_scale"], shift.get("phase", math.pi))
    sc = SPLITS[split]
    m = (setup.T - setup.n) * setup.sub
    rows, bank_out = [], {b: [] for b, _ in banks}
    for regime in regimes:
        par = epi.draw_parameters(wc.rng_stream(base_seed, wc.S_PARAM, stage, cohort, sc, regime))
        for hi in range(H):
            idx = (stage, cohort, sc, regime, hi)
            nb = epi.burn_samples(wc.rng_stream(base_seed, epi.S_BURN, *idx))
            zp = wc.rng_stream(base_seed, wc.S_PRE, *idx).standard_normal((nb * setup.sub, 4))
            pre = epi.history_prefix(setup, par, nb, zp)
            A = int(wc.rng_stream(base_seed, wc.S_ASSIGN, *idx).integers(0, 2))
            f6 = f6_vector(pre["obs"][-setup.kernel.size:], setup.h)
            ex = ext_vector(pre["fb"], setup.kernel, setup.h) if want_ext else [math.nan] * 7
            rows.append([cohort, sc, regime, hi, pre["E"], pre["I"], float(pre["eligible"]), float(pre["fail"]),
                         float(A), *par.tolist(), float(nb), 0.0, 0.0, *f6, *ex])
            for b, F in banks:
                if not pre["eligible"]:
                    bank_out[b].append(np.full((F, 2, 8), np.nan, dtype=np.float32))
                    continue
                zf = wc.rng_stream(base_seed, wc.S_FUT, *idx, b).standard_normal((F, m, 4))
                bank_out[b].append(epi.history_bank(setup, par, pre, zf).astype(np.float32))
    return np.asarray(rows, float), {b: np.stack(v) for b, v in bank_out.items()}


HIST_COLS = ("cohort", "split", "regime", "history", "E", "I", "eligible", "prefix_fail", "A",
             "p_a", "p_b", "p_c", "p_d", "p_taux", "p_tauy", "p_P", "p_Q", "p_na", *F13)


def generate(base_seed, stage, cohort, split, n_regimes, H, banks, shift=None, sub=1,
             regime_offset=0, n_jobs=4, want_ext=True, chunk=16):
    """Returns (history DataFrame, {bank: float32 array (N, F, 2 arms, 8 results)})."""
    import pandas as pd
    from joblib import Parallel, delayed
    shift = dict(wc.NOMINAL) if shift is None else shift
    regs = list(range(regime_offset, regime_offset + n_regimes))
    tasks = [(sub, base_seed, stage, cohort, split, regs[i:i + chunk], H, tuple(banks), shift, want_ext)
             for i in range(0, len(regs), chunk)]
    if n_jobs == 1:
        parts = [_chunk(t) for t in tasks]
    else:
        parts = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_chunk)(t) for t in tasks)
    hist = pd.DataFrame(np.concatenate([p[0] for p in parts]), columns=list(HIST_COLS))
    for c in ("cohort", "split", "regime", "history"):
        hist[c] = hist[c].astype(np.int64)
    hist["eligible"] = hist["eligible"] > 0.5
    hist["A"] = hist["A"].astype(np.int64)
    out = {b: np.concatenate([p[1][b] for p in parts]) for b, _ in banks}
    return hist, out


def bank_means(arr):
    """History-level means over futures for a (N,F,2,8) bank -> dict of (N,) arrays."""
    with np.errstate(invalid="ignore"):
        m = np.nanmean(arr.astype(np.float64), axis=1)
    return {"y0": m[:, 0, 0], "y1": m[:, 1, 0], "dose": m[:, 1, 1], "burden0": m[:, 0, 2],
            "burden1": m[:, 1, 2], "act0": m[:, 0, 3], "act1": m[:, 1, 3], "recur0": m[:, 0, 4],
            "recur1": m[:, 1, 4], "fail": m[:, 0, 5] + m[:, 1, 5]}
