"""Independent reference implementation of the Wilson-Cowan task (Kaggle-only).

Written separately from wc.py: SciPy `lfilter` with explicit state for the
high-pass proxy, NumPy pairwise arithmetic for the kernel and FIR, full stored
trajectories, and endpoint extraction after the fact from the stored state.
It shares no numerical routine with the production engine.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, lfilter


def simulate(par, eps_pre, eps_fut, treat, h=0.001, sensor_gain=1.0, delay=0, noise=None,
             actuator_gain=1.0, gain=3.0, cap=3.0, budget=6.0, active_s=5.0):
    a_, b_, c_, d_, tx, ty, P, Q = [float(v) for v in par[:8]]
    n, m = len(eps_pre), len(eps_fut)
    T = n + m
    eps = np.vstack((eps_pre, eps_fut))
    bb, aa = butter(4, 5.0, btype="highpass", fs=1.0 / h)
    zi = np.zeros(max(len(aa), len(bb)) - 1)
    t = np.arange(-2000, 1) * h
    kern = np.cos(2 * np.pi * 20.0 * t - math.pi) * np.exp(20.0 * 1.25 * t)
    kern = kern - math.fsum(kern) / len(kern)
    u = np.zeros((T + 1, 2))
    u[0] = (0.3, 0.1)
    lfp = np.zeros(T)
    sensed = np.zeros(T)
    stim_trace = np.zeros(T)
    dose = 0.0
    for i in range(T):
        E, I = u[i]
        y, zi = lfilter(bb, aa, [0.5 * E - 0.4 * I], zi=zi)
        lfp[i] = y[0]
        sensed[i] = (sensor_gain * lfp[i - delay] if i - delay >= 0 else 0.0) + (0.0 if noise is None else noise[i])
        stim = 0.0
        if treat and n <= i < n + int(round(active_s / h)) and budget - dose > 0:
            w = max(float(np.dot(kern, sensed[i - 2000:i + 1])) - 0.7, 0.0)
            stim = min(gain * w, cap)
            if stim * h > budget - dose:
                stim = (budget - dose) / h
            dose += stim * h
        stim_trace[i] = stim
        fe = 1.0 / (1.0 + math.exp(-(a_ * E - b_ * I + P + actuator_gain * stim - 4.0)))
        fi = 1.0 / (1.0 + math.exp(-(c_ * E - d_ * I + Q - 4.0)))
        u[i + 1, 0] = E + h * ((-E + fe) / tx + eps[i, 0])
        u[i + 1, 1] = I + h * ((-I + fi) / ty + eps[i, 1])
    return u, lfp, stim_trace, dose


def endpoint(u, n, h=0.001, thr=0.1, sustain_s=0.25):
    """Restricted time from the decision to completion of the first run of
    >= ceil(sustain/h)+1 consecutive samples with E+I < thr (after-the-fact scan)."""
    s = u[:, 0] + u[:, 1]
    need = int(math.ceil(sustain_s / h)) + 1
    quiet = s < thr
    run = 0
    for col in range(n + 1):
        run = run + 1 if quiet[col] else 0
    if run >= need:
        return 0.0
    for col in range(n + 1, len(s)):
        run = run + 1 if quiet[col] else 0
        if run >= need:
            return (col - n) * h
    return (len(s) - 1 - n) * h
