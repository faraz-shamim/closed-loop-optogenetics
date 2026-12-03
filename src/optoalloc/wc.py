"""Wilson-Cowan / CLOSe-convention simulator (Kaggle-only execution).

The discrete update follows the audited CLOSe update:
explicit Euler-Maruyama at h = 1 ms, a 4th-order 5 Hz Butterworth high-pass
field-potential proxy evaluated with the same transposed-direct-form-II scalar
recursion, the same mean-centred 2001-tap phase kernel and the same amplitude
and integrated-input caps.  Two documented, outcome-neutral changes are made
for speed: (i) the feedback FIR is evaluated only when it can influence the
dynamics (controller enabled, inside the action window, budget remaining);
(ii) endpoints are accumulated inside the loop instead of from stored traces.
Bitwise parity with a reference implementation was tested during development.

Additions (all identity at their defaults): sensor gain,
actuator gain and a sub-stepping factor used solely for the step-refinement
adequacy check.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import platform

import numpy as np
from numba import njit, prange

# Fixed seed-namespace string hashed into every random stream; changing it changes every draw.
SEED_NAMESPACE = "OPTO_V3_20261116"
# Random-stream identifiers.
S_PARAM, S_PRE, S_PRE_OBS, S_ASSIGN, S_FUT, S_FUT_OBS, S_LEARN, S_TIES, S_PERM = range(1, 10)
BANK_ASSIGNED, BANK_P, BANK_C, BANK_CAL = 0, 1, 2, 3

H0 = 0.001
DECISION_S, HORIZON_S, ACTIVE_S = 5.0, 10.0, 5.0
THRESH, SUSTAIN_S = 0.1, 0.25
GAIN, AMP_CAP, DOSE_CAP = 3.0, 3.0, 6.0
INPFREQ, KDECAY, PHASE, STDX, OFFSET = 20.0, 1.25, math.pi, 1.0, 0.7


def require_kaggle():
    if platform.system() != "Linux" or not Path("/kaggle/working").is_dir():
        raise RuntimeError("Numerical execution is authorised only inside Kaggle.")


def _ns16(namespace):
    return list(hashlib.sha256(namespace.encode()).digest()[:16])


def rng_stream(base_seed, stream, *index):
    """Index-addressed PCG64 tree: (stream, stage, cohort, split, regime, history, bank, condition)."""
    seed = np.random.SeedSequence([int(base_seed), *_ns16(SEED_NAMESPACE), int(stream), *[int(i) for i in index]])
    return np.random.Generator(np.random.PCG64(seed))


def highpass(sub=1):
    from scipy.signal import butter
    b, a = butter(4, 5.0, btype="highpass", fs=1000.0 * sub)
    b = np.asarray(b, float) / a[0]
    a = np.asarray(a, float) / a[0]
    return b, a


def phase_kernel(sub=1, inpfreq=INPFREQ, k=KDECAY, phase=PHASE):
    h = H0 / sub
    x = np.arange(-2000 * sub, 1, dtype=float) * h
    kernel = np.cos(inpfreq * 2.0 * np.pi * x - phase)
    kernel *= np.exp(inpfreq * k * x)
    acc = 0.0
    for v in kernel:  # ascending binary64 sum, as in the Octave source
        acc += float(v)
    kernel -= acc / kernel.size
    if sub != 1:
        kernel = kernel / sub  # keep the FIR a fixed-time integral under refinement
    return kernel


def draw_parameters(r, shift=None):
    """Source-centred regime distribution; returns [a,b,c,d,taux,tauy,P,Q,na].

    `shift`: dict with optional 'widen' (multiplier on every half
    range), 'dP' (additive shift of P) and 'tau_scale' (multiplier on both
    time constants).  Draw order is unchanged so that shift conditions share
    the underlying uniforms with the nominal condition.
    """
    widen = 1.0 if not shift else float(shift.get("widen", 1.0))
    dP = 0.0 if not shift else float(shift.get("dP", 0.0))
    ts = 1.0 if not shift else float(shift.get("tau_scale", 1.0))
    rel = r.uniform(-0.1, 0.1, size=5) * widen
    P = -0.3 + r.uniform(-0.5, 0.5) * widen + dP
    Q = -15.0 + r.uniform(-0.5, 0.5) * widen
    na = 0.2 + (float(r.uniform(0.15, 0.25)) - 0.2) * widen
    return np.array([17 * (1 + rel[0]), 10 * (1 + rel[1]), 40 * (1 + rel[2]), 0.0,
                     0.0264 * (1 + rel[3]) * ts, 0.012 * (1 + rel[4]) * ts, P, Q, na], dtype=np.float64)


@njit(cache=False, fastmath=False)
def _filt(b, a, x, st):
    order = len(st)
    y = st[0] + b[0] * x
    for j in range(order - 1):
        st[j] = st[j + 1] - a[j + 1] * y + b[j + 1] * x
    st[order - 1] = b[order] * x - a[order] * y
    return y


@njit(cache=False, fastmath=False)
def _sig(z):
    if z > 709.0:
        return 0.0
    if z < -709.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(z))


@njit(cache=False, fastmath=False)
def wc_prefix(par, h, n, eps, noise, miss, sgain, delay, drift, b, a, raw, obs, fb, st, stride):
    """Unstimulated causal history 0..decision.  Fills raw/obs/fb[0:n], mutates st.

    Returns (E, I, trailing_quiet_run, fail_step).
    """
    aa, bb, cc, dd, taux, tauy, P, Q = par[0], par[1], par[2], par[3], par[4], par[5], par[6], par[7]
    E, I = 0.3, 0.1
    run = 1 if (E + I) < THRESH else 0
    for i in range(n):
        x = -0.4 * I + 0.5 * E
        raw[i] = _filt(b, a, x, st)
        src = i - delay
        m = 0.0 if src < 0 else sgain * raw[src]
        m += noise[i] + drift * (i * h)
        if miss[i]:
            obs[i] = math.nan
            fb[i] = fb[i - 1] if i > 0 else 0.0
        else:
            obs[i] = m
            fb[i] = m
        ze = -(aa * E - bb * I + P + 0.0 - 4.0)
        zi = -(cc * E - dd * I + Q + 0.0 - 4.0)
        de = (-E + _sig(ze)) / taux + eps[i, 0]
        di = (-I + _sig(zi)) / tauy + eps[i, 1]
        E = E + h * de
        I = I + h * di
        if not (math.isfinite(E) and math.isfinite(I) and math.isfinite(raw[i])):
            return E, I, 0, i
        if (i + 1) % stride == 0:
            run = run + 1 if (E + I) < THRESH else 0
    return E, I, run, -1


@njit(cache=False, fastmath=False)
def wc_branch(par, h, n, T, E0, I0, run0, st0, raw, fb, eps, noise, miss, sgain, delay,
              drift, b, a, kernel, treat, gain, amp_cap, budget, act_steps, again,
              sustain, stride, out):
    """Continue one branch from the decision.  raw/fb hold the prefix in [0:n] and
    are overwritten in [n:T].  out = [duration, dose, burden, active_time,
    recurrence, fail, time_to_first_quiet_sample, saturated_steps]."""
    aa, bb, cc, dd, taux, tauy, P, Q = par[0], par[1], par[2], par[3], par[4], par[5], par[6], par[7]
    st = st0.copy()
    klen = len(kernel)
    E, I = E0, I0
    run = run0
    dose = 0.0
    sat = 0
    horizon = (T - n) * h
    duration = horizon
    done = False
    if run >= sustain:
        duration = 0.0
        done = True
    burden = 0.0
    prev_ex = max(E + I - THRESH, 0.0)
    active = 0
    recur = 0.0
    first_quiet = horizon
    fq_seen = False
    fail = 0.0
    act_end = n + act_steps
    for i in range(n, T):
        x = -0.4 * I + 0.5 * E
        raw[i] = _filt(b, a, x, st)
        src = i - delay
        m = 0.0 if src < 0 else sgain * raw[src]
        m += noise[i - n] + drift * (i * h)
        if miss[i - n]:
            fb[i] = fb[i - 1]
        else:
            fb[i] = m
        stim = 0.0
        if treat and i < act_end and (budget - dose) > 0.0:
            acc = 0.0
            first = i - klen + 1
            for j in range(klen):
                acc += kernel[j] * fb[first + j]
            w = max((acc - OFFSET) / STDX, 0.0)
            proposed = gain * w
            allowed = min(proposed, amp_cap)
            remaining = budget - dose
            if allowed * h > remaining:
                allowed = remaining / h
            stim = max(allowed, 0.0)
            dose += stim * h
            if stim < proposed:
                sat += 1
        se = again * stim
        ze = -(aa * E - bb * I + P + se - 4.0)
        zi = -(cc * E - dd * I + Q + 0.0 - 4.0)
        de = (-E + _sig(ze)) / taux + eps[i - n, 0]
        di = (-I + _sig(zi)) / tauy + eps[i - n, 1]
        E = E + h * de
        I = I + h * di
        if not (math.isfinite(E) and math.isfinite(I) and math.isfinite(raw[i])):
            fail = 1.0
            break
        s = E + I
        ex = max(s - THRESH, 0.0)
        burden += 0.5 * (prev_ex + ex) * h
        prev_ex = ex
        if (i + 1 - n) % stride != 0:
            continue
        if s < THRESH:
            run += 1
            if not fq_seen:
                fq_seen = True
                first_quiet = (i + 1 - n) * h
            if (not done) and run >= sustain:
                done = True
                duration = (i + 1 - n) * h
        else:
            run = 0
            active += 1
            if done:
                recur = 1.0
    out[0] = duration
    out[1] = dose
    out[2] = burden
    out[3] = active * h * stride
    out[4] = recur
    out[5] = fail
    out[6] = first_quiet
    out[7] = sat


@njit(cache=False, fastmath=False, parallel=True)
def wc_bank(par, h, n, T, E0, I0, run0, st0, raw0, fb0, eps, noise, miss, sgain, delay,
            drift, b, a, kernel, gain, amp_cap, budget, act_steps, again, sustain, stride, arms):
    """All futures of one history.  eps:(F,T-n,2) noise:(F,T-n) miss:(F,T-n).
    arms: 0 -> both, 1 -> no-action only, 2 -> action only.  Returns (F,2,8)."""
    F = eps.shape[0]
    res = np.full((F, 2, 8), np.nan)
    for f in prange(F):
        raw = np.empty(T)
        fb = np.empty(T)
        for arm in range(2):
            if (arms == 1 and arm == 1) or (arms == 2 and arm == 0):
                continue
            raw[:n] = raw0
            fb[:n] = fb0
            wc_branch(par, h, n, T, E0, I0, run0, st0, raw, fb, eps[f], noise[f], miss[f],
                      sgain, delay, drift, b, a, kernel, arm == 1, gain, amp_cap, budget,
                      act_steps, again, sustain, stride, res[f, arm])
    return res


class Setup:
    """Numerical constants for one sub-stepping factor (1 = published 1 ms step)."""

    def __init__(self, sub=1):
        self.sub = int(sub)
        self.h = H0 / self.sub
        self.n = int(round(DECISION_S / H0)) * self.sub
        self.T = int(round((DECISION_S + HORIZON_S) / H0)) * self.sub
        self.act_steps = int(round(ACTIVE_S / H0)) * self.sub
        # the endpoint is always evaluated on the published 1 ms sampling grid
        self.stride = self.sub
        self.sustain = max(2, int(math.ceil(SUSTAIN_S / H0)) + 1)
        self.b, self.a = highpass(self.sub)
        self.kernel = phase_kernel(self.sub)


NOMINAL = {"sensor_gain": 1.0, "noise_sd": 0.0, "delay_steps": 0, "missing_p": 0.0,
           "drift": 0.0, "actuator_gain": 1.0, "param": None}


def shift_cfg(**kw):
    cfg = dict(NOMINAL)
    cfg.update(kw)
    return cfg


def history_prefix(setup, par, eps_pre, obs_rng, shift):
    """Run one prefix; returns dict with decision state and pre-action signals."""
    n = setup.n
    sd, mp = float(shift["noise_sd"]), float(shift["missing_p"])
    if obs_rng is not None and (sd > 0 or mp > 0):
        noise = obs_rng.normal(0.0, 1.0, n) * sd
        miss = obs_rng.random(n) < mp
    else:
        noise = np.zeros(n)
        miss = np.zeros(n, dtype=np.bool_)
    raw, obs, fb = np.empty(n), np.empty(n), np.empty(n)
    st = np.zeros(len(setup.a) - 1)
    E, I, run, fail = wc_prefix(par, setup.h, n, eps_pre, noise, miss, float(shift["sensor_gain"]),
                                int(shift["delay_steps"]) * setup.sub, float(shift["drift"]),
                                setup.b, setup.a, raw, obs, fb, st, setup.stride)
    return {"E": E, "I": I, "run": run, "fail": fail, "raw": raw, "obs": obs, "fb": fb, "st": st,
            "eligible": bool(fail < 0 and (E + I) >= THRESH)}


def history_bank(setup, par, pre, eps_f, obs_rng, shift, arms=0):
    """Paired continuations with common innovations/observation errors. eps_f:(F,T-n,2)."""
    F, m = eps_f.shape[0], setup.T - setup.n
    sd, mp = float(shift["noise_sd"]), float(shift["missing_p"])
    if obs_rng is not None and (sd > 0 or mp > 0):
        noise = obs_rng.normal(0.0, 1.0, (F, m)) * sd
        miss = obs_rng.random((F, m)) < mp
    else:
        noise = np.zeros((F, m))
        miss = np.zeros((F, m), dtype=np.bool_)
    return wc_bank(par, setup.h, setup.n, setup.T, pre["E"], pre["I"], pre["run"], pre["st"],
                   pre["raw"], pre["fb"], eps_f, noise, miss, float(shift["sensor_gain"]),
                   int(shift["delay_steps"]) * setup.sub, float(shift["drift"]), setup.b, setup.a,
                   setup.kernel, GAIN, AMP_CAP, DOSE_CAP, setup.act_steps,
                   float(shift["actuator_gain"]), setup.sustain, setup.stride, arms)
