"""Pre-action observation features (no latent state, parameters or outcomes).

F6  : the six frozen spectral features of the last 2 model seconds of
      the observed field-potential proxy (identical arithmetic to
      code/simulation_selection.py::_feature_vector).
F13 : F6 plus seven controller-aware features that a deployed controller can
      compute before acting, because its own feedback law is known: the
      would-be feedback drive, 20 Hz envelope/phase and short-window amplitude.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import welch

F6 = ("log_rms", "log_total_power", "relative_5_15Hz_power", "relative_15_30Hz_power",
      "spectral_centroid", "lag_20ms_autocorrelation")
EXT = ("ctrl_drive_now", "ctrl_drive_pos_mean_500ms", "log_env_fc", "cos_phase_fc",
       "sin_phase_fc", "log_rms_250ms", "log_rms_slope_500ms")
F13 = F6 + EXT
_trapz = getattr(np, "trapezoid", None) or np.trapz


def f6_vector(history, h=0.001, f_ref=20.0):
    """Six field-potential features. Bands/lag are expressed relative to the controller design
    frequency f_ref so the definition is model-clock independent:
    [0.25,0.75] f_ref, [0.75,1.5] f_ref and lag 0.4/f_ref (5-15 Hz, 15-30 Hz and
    20 ms at f_ref = 20 Hz, i.e. the frozen definition)."""
    x = np.asarray(history, dtype=float).reshape(-1)
    good = np.isfinite(x)
    z = x[good]
    out = [math.nan] * 6
    fs = 1.0 / h
    if z.size:
        out[0] = float(np.log(max(np.sqrt(np.mean(z * z)), 1e-12)))
        edges = np.diff(np.r_[False, good, False].astype(np.int8))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        spectra = []
        nper = int(round(1.024 * 20.0 / f_ref / h))
        for left, right in zip(starts, stops):
            seg = x[left:right]
            if seg.size >= 32:
                f, psd = welch(seg, fs=fs, nperseg=min(nper, seg.size), detrend="constant", scaling="density")
                spectra.append((f, psd, seg.size))
        if spectra:
            grid = np.arange(0.0, 500.0001, 0.5) * (f_ref / 20.0)
            psd = sum(np.interp(grid, f, v, left=0.0, right=0.0) * n for f, v, n in spectra) / sum(n for _, _, n in spectra)
            total = float(_trapz(psd, grid))
            lo = (grid >= 0.25 * f_ref) & (grid <= 0.75 * f_ref)
            hi = (grid >= 0.75 * f_ref) & (grid <= 1.5 * f_ref)
            p5 = float(_trapz(psd[lo], grid[lo]))
            p15 = float(_trapz(psd[hi], grid[hi]))
            out[1] = float(np.log(max(total, 1e-24)))
            out[2] = p5 / total if total > 0 else math.nan
            out[3] = p15 / total if total > 0 else math.nan
            out[4] = float(_trapz(grid * psd, grid) / total) if total > 0 else math.nan
    lag = max(1, int(round(0.4 / f_ref / h)))
    if x.size > lag:
        pair = np.isfinite(x[:-lag]) & np.isfinite(x[lag:])
        if pair.sum() >= 2:
            left, right = x[:-lag][pair], x[lag:][pair]
            left, right = left - left.mean(), right - right.mean()
            denom = math.sqrt(float(np.dot(left, left) * np.dot(right, right)))
            out[5] = float(np.dot(left, right) / denom) if denom else 0.0
    return out


def ext_vector(fb, kernel, h=0.001, f_ref=20.0, offset=0.7, stdx=1.0):
    """Controller-aware features from the pre-action feedback signal fb[0:n]
    (the sensor stream the controller itself would use; missing samples are
    already held).  Uses only samples strictly before the decision."""
    fb = np.asarray(fb, float)
    n, klen = fb.size, kernel.size
    per = 1.0 / f_ref
    w500 = int(round(10 * per / h))          # 500 ms at 20 Hz
    w250 = int(round(5 * per / h))
    wenv = int(round(4 * per / h))           # 200 ms
    seg = fb[n - klen - w500 + 1:]
    drive = (np.correlate(seg, kernel, mode="valid") - offset) / stdx   # length w500
    drive_now = float(drive[-1])
    drive_pos = float(np.mean(np.maximum(drive, 0.0)))
    t = (np.arange(-wenv, 0) * h)
    win = np.hanning(wenv)
    c = np.sum(fb[n - wenv:] * win * np.exp(-2j * np.pi * f_ref * t)) * 2.0 / win.sum()
    amp = abs(c)
    ph = math.atan2(c.imag, c.real)
    rms = lambda v: math.sqrt(float(np.mean(v * v)))
    r250 = rms(fb[n - w250:])
    r_last, r_prev = rms(fb[n - w500:]), rms(fb[n - 2 * w500:n - w500])
    lg = lambda v: math.log(max(v, 1e-12))
    return [drive_now, drive_pos, lg(amp), math.cos(ph), math.sin(ph), lg(r250), lg(r_last) - lg(r_prev)]
