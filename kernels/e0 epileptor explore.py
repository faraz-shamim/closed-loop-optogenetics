"""E0 - Epileptor exploration (DEVELOPMENT ONLY; nothing here is confirmatory).
 1. derivative parity of an independent port against installed TVB (if installable)
 2. deterministic default dynamics: ictal/interictal structure, fast frequency
 3. open-loop probe: effect of a brief current on seizure offset vs seizure phase
Outputs traces/plots used to DESIGN the second-model task before any policy outcome exists.
"""
import json, math, os, subprocess, sys, time, traceback
import numpy as np
OUT = "/kaggle/working/e0"; os.makedirs(OUT, exist_ok=True)
R = {"kernel": KERNEL_SLUG, "package_sha256": PACKAGE_SHA256, "main_sha256": MAIN_SHA256, "stage": "development"}

DEF = dict(a=1.0, b=3.0, c=1.0, d=5.0, r=0.00035, x0=-1.6, Iext=3.1, slope=0.0, Iext2=0.45, tau=10.0, aa=6.0, bb=2.0)

def dfun(y, p=DEF, I1=0.0, I2=0.0):
    x1, y1, z, x2, y2, g = y
    f1 = np.where(x1 < 0.0, -p["a"] * x1 ** 2 + p["b"] * x1, p["slope"] - x2 + 0.6 * (z - 4.0) ** 2) * x1
    d = np.empty_like(y)
    d[0] = y1 - z + p["Iext"] + I1 + f1
    d[1] = p["c"] - p["d"] * x1 ** 2 - y1
    d[2] = p["r"] * (4.0 * (x1 - p["x0"]) + np.where(z < 0.0, -0.1 * z ** 7, 0.0) - z)
    d[3] = -y2 + x2 - x2 ** 3 + p["Iext2"] + p["bb"] * g - 0.3 * (z - 3.5) + I2
    d[4] = (-y2 + np.where(x2 < -0.25, 0.0, p["aa"] * (x2 + 0.25))) / p["tau"]
    d[5] = -0.01 * (g - 0.1 * x1)
    return d

def heun(y, dt, p=DEF, I1=0.0, I2=0.0, noise=None):
    k1 = dfun(y, p, I1, I2)
    yp = y + dt * k1 + (0.0 if noise is None else noise)
    k2 = dfun(yp, p, I1, I2)
    return y + 0.5 * dt * (k1 + k2) + (0.0 if noise is None else noise)

# - 1. TVB parity
try:
    t0 = time.time()
    log = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tvb-library==2.10.0"], capture_output=True, text=True, timeout=900)
    R["tvb_install"] = {"returncode": log.returncode, "stderr_tail": log.stderr[-800:], "seconds": time.time() - t0}
    from tvb.simulator.models.epileptor import Epileptor
    import tvb.simulator.models.epileptor as tmod, hashlib
    m = Epileptor(); m.configure()
    rng = np.random.default_rng(7)
    S = rng.uniform([-2.2, -20, -0.5, -2, -0.5, -0.5], [1.5, 2, 5.5, 1.5, 2, 0.5], size=(2000, 6)).T
    S[:, :6] = np.array([[-1e-9, 1e-9, 0.5, -0.3, 0.0, 1.0], [0, 0, 0, 0, 0, 0], [-1e-9, 1e-9, 3, 3.9, 4.1, 2], [-0.25 - 1e-9, -0.25 + 1e-9, -0.25, 0, -1, 1],
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
    ref = m.dfun(S[:, :, None], np.zeros((2, S.shape[1], 1)))[:, :, 0]
    mine = dfun(S)
    R["tvb_parity"] = {"status": "executed", "tvb_version": __import__("importlib.metadata", fromlist=["version"]).version("tvb-library"),
                       "states": int(S.shape[1]), "max_abs_diff": float(np.max(np.abs(ref - mine))),
                       "max_rel_diff": float(np.max(np.abs(ref - mine) / (1e-12 + np.abs(ref)))),
                       "tvb_defaults": {k: float(np.asarray(getattr(m, k)).ravel()[0]) for k in ("a", "b", "c", "d", "r", "x0", "Iext", "slope", "Iext2", "tau", "aa", "bb", "tt")},
                       "tvb_source_sha256": hashlib.sha256(open(tmod.__file__, "rb").read()).hexdigest()}
except Exception as exc:
    R["tvb_parity"] = {"status": "unavailable_or_failed", "error": repr(exc), "trace": traceback.format_exc()[-1500:]}
print(json.dumps({k: R[k] for k in ("tvb_install", "tvb_parity") if k in R}, indent=1, default=str), flush=True)
json.dump(R, open(f"{OUT}/E0_RESULT.json", "w"), indent=1, default=str)

# - 2. deterministic default dynamics
dt, Tend, rec = 0.05, 16000.0, 2          # record every 0.1 tu
y = np.array([-1.5, -10.0, 3.0, -1.0, 0.5, 0.1])
n = int(Tend / dt)
tr = np.empty((n // rec, 6))
for i in range(n):
    y = heun(y, dt)
    if i % rec == rec - 1:
        tr[i // rec] = y
t = (np.arange(len(tr)) + 1) * dt * rec
x1, z, lfp = tr[:, 0], tr[:, 2], tr[:, 3] - tr[:, 0]
w = int(20 / (dt * rec))
x1max = np.array([x1[max(0, i - w):i + 1].max() for i in range(0, len(x1), 10)])
tt = t[::10]
ict = x1max > 0.0                        # a fast discharge (x1 > 0) occurred within the last 20 tu
edges = np.flatnonzero(np.diff(ict.astype(int)))
segs = [(float(tt[a + 1]), float(tt[b + 1]), bool(ict[a + 1])) for a, b in zip(edges[:-1], edges[1:])]
R["deterministic"] = {"segments": segs[:20], "x1_range": [float(x1.min()), float(x1.max())], "z_range": [float(z.min()), float(z.max())],
                      "lfp_range": [float(lfp.min()), float(lfp.max())]}
ictal = [s for s in segs if s[2]]
if ictal:
    a, b, _ = ictal[len(ictal) // 2]
    m = (t >= a) & (t <= b)
    seg = lfp[m] - lfp[m].mean()
    f = np.fft.rfftfreq(len(seg), dt * rec); pw = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    order = np.argsort(pw)[::-1][:8]
    R["deterministic"]["ictal_spectrum_peaks_cycles_per_tu"] = [[float(f[k]), float(pw[k] / pw.max())] for k in order]
    xs = x1[m]
    up = np.flatnonzero((xs[:-1] < 0) & (xs[1:] >= 0))
    R["deterministic"]["x1_upcrossings_in_ictal"] = int(len(up))
    R["deterministic"]["median_inter_discharge_interval_tu"] = float(np.median(np.diff(up)) * dt * rec) if len(up) > 2 else None
    R["deterministic"]["discharge_interval_quantiles"] = [float(v) for v in np.quantile(np.diff(up) * dt * rec, [0.05, 0.25, 0.5, 0.75, 0.95])] if len(up) > 5 else None
    R["deterministic"]["z_at_onset_offset"] = [float(np.interp(a, t, z)), float(np.interp(b, t, z))]
    R["deterministic"]["x1_ictal_quantiles"] = [float(v) for v in np.quantile(xs, [0.01, 0.25, 0.5, 0.75, 0.99])]
    inter = [s for s in segs if not s[2]]
    if inter:
        a2, b2, _ = inter[len(inter) // 2]
        R["deterministic"]["x1_interictal_quantiles"] = [float(v) for v in np.quantile(x1[(t >= a2) & (t <= b2)], [0.01, 0.25, 0.5, 0.75, 0.99])]
print(json.dumps(R["deterministic"], indent=1), flush=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(4, 1, figsize=(13, 10))
ax[0].plot(t, x1, lw=0.3); ax[0].set_ylabel("x1")
ax[1].plot(t, z, lw=0.6); ax[1].set_ylabel("z")
ax[2].plot(t, lfp, lw=0.3); ax[2].set_ylabel("x2-x1")
if ictal:
    a, b, _ = ictal[len(ictal) // 2]; mm = (t >= a - 50) & (t <= a + 250)
    ax[3].plot(t[mm], x1[mm], lw=0.6, label="x1"); ax[3].plot(t[mm], tr[mm, 3], lw=0.6, label="x2"); ax[3].legend(); ax[3].set_ylabel("onset zoom")
fig.tight_layout(); fig.savefig(f"{OUT}/deterministic_trace.png", dpi=80); plt.close(fig)
json.dump(R, open(f"{OUT}/E0_RESULT.json", "w"), indent=1, default=str)

# -- 3. open-loop probe
# From the middle ictal segment: restart copies at phases of the seizure and apply a constant current.
probe = []
if len(ictal) >= 2:
    a, b, _ = ictal[1]
    dur = b - a
    def state_at(time_):
        return tr[int(round(time_ / (dt * rec))) - 1].copy()
    def offset_after(y0, I1, I2, stim_len, horizon=6000.0):
        """returns (time to first offset, whether ictal activity re-starts within 500 tu after that offset)"""
        yv = y0.copy(); last_spike = 0.0; off = None; steps = int(horizon / dt)
        for i in range(steps):
            tnow = i * dt
            on = tnow < stim_len
            yv = heun(yv, dt, DEF, I1 if on else 0.0, I2 if on else 0.0)
            if yv[0] > 0.0:
                if off is not None and tnow - off < 500.0:
                    return off, True
                last_spike = tnow
            if off is None and tnow - last_spike > 60.0:
                off = last_spike
            if off is not None and tnow - off > 500.0:
                return off, False
        return (off if off is not None else horizon), False
    for ph in (0.1, 0.3, 0.5, 0.7, 0.85, 0.95):
        y0 = state_at(a + ph * dur)
        base, _ = offset_after(y0, 0.0, 0.0, 0.0)
        for target in ("x1", "x2"):
            for amp in (-1.0, -0.3, 0.3, 1.0):
                for L in (100.0, 400.0):
                    off, re = offset_after(y0, amp if target == "x1" else 0.0, amp if target == "x2" else 0.0, L)
                    probe.append({"phase": ph, "target": target, "amp": amp, "len": L, "untreated_remaining": base,
                                  "treated_remaining": off, "benefit": base - off, "reignites_within_500": re, "z0": float(y0[2])})
        print("phase", ph, "done", flush=True)
    import pandas as pd
    PB = pd.DataFrame(probe); PB.to_csv(f"{OUT}/open_loop_probe.csv", index=False)
    pd.set_option("display.width", 220)
    print(PB.pivot_table(index=["target", "amp", "len"], columns="phase", values="benefit").round(0).to_string())
    print(PB.pivot_table(index=["target", "amp", "len"], columns="phase", values="reignites_within_500").to_string())
    R["probe"] = {"ictal_segment": [a, b], "rows": len(PB)}
json.dump(R, open(f"{OUT}/E0_RESULT.json", "w"), indent=1, default=str)
print("E0 COMPLETE")
