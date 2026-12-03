"""Second dynamical family: six-state Epileptor (Jirsa et al. 2014; TVB 2.10.0
`Epileptor` defaults, derivative parity tested against the installed TVB source).

Task mapping (declared modelling assumptions, not biological calibration):
* controller clock: one controller sample = 0.1 Epileptor time units (tu), so the
  dominant ictal fast discharge (~0.2 cycles/tu) corresponds to the controller's
  design frequency of 20 cycles per 1000 samples.  1000 samples are called one
  "second-equivalent" (s-eq) purely to share the Wilson-Cowan protocol constants.
* observable: TVB's default x2 - x1, divided by a frozen amplitude constant and
  passed through the *same* digital high-pass, phase kernel, offset, gain,
  amplitude cap and integrated-input cap as the Wilson-Cowan controller.
* actuator: the rectified controller output enters the first population as an
  inhibitory current  I1 = -ACT_SCALE * stim  (a phenomenological current; not an
  opsin, cell type, or optical energy).
* eligibility / endpoint: ictal iff x1 >= QTHR at the decision; outcome is the
  restricted time to confirmation of x1 < QTHR sustained for 0.25 s-eq.
Integration: stochastic Heun (additive noise), `sub` steps per controller sample.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from . import wc

TU_PER_SAMPLE = 0.1
QTHR = -0.9
KEEP = 5000                      # pre-action samples retained (5 s-eq)
A_, B_, C_, D_, IEXT, SLOPE, AA, BB = 1.0, 3.0, 1.0, 5.0, 3.1, 0.0, 6.0, 2.0
Y_INIT = (-1.5, -10.0, 3.0, -1.0, 0.5, 0.1)
S_BURN = 21                      # extra seed stream for burn-in length


def draw_parameters(r, shift=None):
    """[x0, r, Iext2, tau, sig_fast, sig_slowpop]: regimes around the published defaults."""
    x0 = r.uniform(-1.8, -1.4)
    rr = 0.00035 * r.uniform(0.8, 1.25)
    i2 = 0.45 * (1 + r.uniform(-0.1, 0.1))
    tau = 10.0 * (1 + r.uniform(-0.1, 0.1))
    s1 = r.uniform(0.01, 0.03)
    s2 = r.uniform(0.01, 0.03)
    return np.array([x0, rr, i2, tau, s1, s2], dtype=np.float64)


@njit(cache=False, fastmath=False)
def _rhs(y, par, I1, d):
    x1, y1, z, x2, y2, g = y[0], y[1], y[2], y[3], y[4], y[5]
    if x1 < 0.0:
        f1 = (-A_ * x1 * x1 + B_ * x1) * x1
    else:
        f1 = (SLOPE - x2 + 0.6 * (z - 4.0) ** 2) * x1
    d[0] = y1 - z + IEXT + I1 + f1
    d[1] = C_ - D_ * x1 * x1 - y1
    h = 4.0 * (x1 - par[0])
    if z < 0.0:
        h += -0.1 * z ** 7
    d[2] = par[1] * (h - z)
    d[3] = -y2 + x2 - x2 ** 3 + par[2] + BB * g - 0.3 * (z - 3.5)
    f2 = 0.0 if x2 < -0.25 else AA * (x2 + 0.25)
    d[4] = (-y2 + f2) / par[3]
    d[5] = -0.01 * (g - 0.1 * x1)


@njit(cache=False, fastmath=False)
def _advance(y, par, I1, sub, dt, z, k1, k2, yp):
    """`sub` stochastic-Heun steps; z:(sub,4) standard normals for (x1,y1,x2,y2)."""
    sq = math.sqrt(dt)
    for s in range(sub):
        _rhs(y, par, I1, k1)
        n0, n1 = par[4] * sq * z[s, 0], par[4] * sq * z[s, 1]
        n3, n4 = par[5] * sq * z[s, 2], par[5] * sq * z[s, 3]
        for j in range(6):
            yp[j] = y[j] + dt * k1[j]
        yp[0] += n0; yp[1] += n1; yp[3] += n3; yp[4] += n4
        _rhs(yp, par, I1, k2)
        for j in range(6):
            y[j] = y[j] + 0.5 * dt * (k1[j] + k2[j])
        y[0] += n0; y[1] += n1; y[3] += n3; y[4] += n4


@njit(cache=False, fastmath=False)
def epi_prefix(par, nb, sub, zf, b, a, s_lfp, raw, st, y):
    """Burn-in of nb samples without stimulation; keeps the last KEEP proxy samples."""
    dt = TU_PER_SAMPLE / sub
    k1, k2, yp = np.empty(6), np.empty(6), np.empty(6)
    run = 0
    for i in range(nb):
        v = wc._filt(b, a, (y[3] - y[0]) / s_lfp, st)
        if i >= nb - KEEP:
            raw[i - (nb - KEEP)] = v
        _advance(y, par, 0.0, sub, dt, zf[i * sub:(i + 1) * sub], k1, k2, yp)
        ok = True
        for j in range(6):
            if not math.isfinite(y[j]):
                ok = False
        if not ok:
            return 0, i
        run = run + 1 if y[0] < QTHR else 0
    return run, -1


@njit(cache=False, fastmath=False)
def epi_branch(par, n, T, sub, y0, run0, st0, fb, zf, s_lfp, b, a, kernel, treat, gain,
               amp_cap, budget, act_steps, act_scale, sustain, out):
    dt = TU_PER_SAMPLE / sub
    hs = 0.001                         # controller-clock seconds per sample
    k1, k2, yp = np.empty(6), np.empty(6), np.empty(6)
    y = y0.copy()
    st = st0.copy()
    klen = len(kernel)
    run = run0
    dose = 0.0
    sat = 0
    horizon = (T - n) * hs
    duration = horizon
    done = run >= sustain
    if done:
        duration = 0.0
    burden = 0.0
    prev_ex = max(y[0] - QTHR, 0.0)
    active = 0
    recur = 0.0
    first_quiet = horizon
    fq_seen = False
    fail = 0.0
    for i in range(n, T):
        fb[i] = wc._filt(b, a, (y[3] - y[0]) / s_lfp, st)
        stim = 0.0
        if treat and i < n + act_steps and (budget - dose) > 0.0:
            acc = 0.0
            first = i - klen + 1
            for j in range(klen):
                acc += kernel[j] * fb[first + j]
            w = max((acc - wc.OFFSET) / wc.STDX, 0.0)
            proposed = gain * w
            allowed = min(proposed, amp_cap)
            remaining = budget - dose
            if allowed * hs > remaining:
                allowed = remaining / hs
            stim = max(allowed, 0.0)
            dose += stim * hs
            if stim < proposed:
                sat += 1
        _advance(y, par, -act_scale * stim, sub, dt, zf[(i - n) * sub:(i - n + 1) * sub], k1, k2, yp)
        ok = True
        for j in range(6):
            if not math.isfinite(y[j]):
                ok = False
        if not ok:
            fail = 1.0
            break
        ex = max(y[0] - QTHR, 0.0)
        burden += 0.5 * (prev_ex + ex) * hs
        prev_ex = ex
        if y[0] < QTHR:
            run += 1
            if not fq_seen:
                fq_seen = True
                first_quiet = (i + 1 - n) * hs
            if (not done) and run >= sustain:
                done = True
                duration = (i + 1 - n) * hs
        else:
            run = 0
            active += 1
            if done:
                recur = 1.0
    out[0] = duration; out[1] = dose; out[2] = burden; out[3] = active * hs
    out[4] = recur; out[5] = fail; out[6] = first_quiet; out[7] = sat


@njit(cache=False, fastmath=False, parallel=True)
def epi_bank(par, n, T, sub, y0, run0, st0, fb0, zf, s_lfp, b, a, kernel, gain, amp_cap,
             budget, act_steps, act_scale, sustain):
    F = zf.shape[0]
    res = np.full((F, 2, 8), np.nan)
    for f in prange(F):
        fb = np.empty(T)
        for arm in range(2):
            fb[:n] = fb0
            epi_branch(par, n, T, sub, y0, run0, st0, fb, zf[f], s_lfp, b, a, kernel, arm == 1,
                       gain, amp_cap, budget, act_steps, act_scale, sustain, res[f, arm])
    return res


class Setup:
    def __init__(self, sub=2, s_lfp=1.0, act_scale=0.1, phase=math.pi):
        base = wc.Setup(1)
        self.sub, self.s_lfp, self.act_scale = int(sub), float(s_lfp), float(act_scale)
        self.h = 0.001
        self.n, self.T = KEEP, KEEP + 10000
        self.act_steps, self.sustain = base.act_steps, base.sustain
        self.b, self.a = base.b, base.a
        self.kernel = wc.phase_kernel(1, phase=phase)


def burn_samples(r):
    return int(r.integers(20000, 40001))


def history_prefix(setup, par, nb, z_pre):
    """z_pre: (nb*sub, 4) standard normals."""
    raw = np.empty(KEEP)
    st = np.zeros(len(setup.a) - 1)
    y = np.array(Y_INIT, dtype=np.float64)
    run, fail = epi_prefix(par, nb, setup.sub, z_pre, setup.b, setup.a, setup.s_lfp, raw, st, y)
    return {"y": y, "run": run, "fail": fail, "raw": raw, "obs": raw, "fb": raw, "st": st,
            "E": float(y[0]), "I": float(y[2]), "eligible": bool(fail < 0 and y[0] >= QTHR)}


def history_bank(setup, par, pre, z_fut):
    """z_fut: (F, 10000*sub, 4)."""
    return epi_bank(par, setup.n, setup.T, setup.sub, pre["y"], pre["run"], pre["st"], pre["fb"],
                    z_fut, setup.s_lfp, setup.b, setup.a, setup.kernel, wc.GAIN, wc.AMP_CAP,
                    wc.DOSE_CAP, setup.act_steps, setup.act_scale, setup.sustain)
