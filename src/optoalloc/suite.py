"""Frozen per-cohort learning / ranking / gate suite shared by development and
confirmatory notebooks (model-agnostic: works on any history table with
feature columns, assignment A, assigned outcome Y and regime ids)."""
from __future__ import annotations

import math

import numpy as np

from . import learners as L
from . import evalpol as E

QS = (0.25, 0.5)
LTT_DELTA = 0.10
LTT_SLICES = 5
BOOT_Q = 0.10
CONF_LEVEL = 0.90
OOD_ALPHA = 0.01


def assigned_table(hist, bank_assigned):
    """Eligible histories with ONE observed outcome (the assigned arm).
    y0_priv is the untreated outcome on the same future: never given to an
    operational learner, used only by the explicitly labelled label-matched
    prognosis variant and privileged diagnostics."""
    el = hist["eligible"].to_numpy()
    t = hist.loc[el].reset_index(drop=True).copy()
    r = bank_assigned[el][:, 0].astype(np.float64)       # (N, 2 arms, 8)
    A = t["A"].to_numpy()
    t["Y"] = np.where(A == 1, r[:, 1, 0], r[:, 0, 0])
    t["dose_obs"] = np.where(A == 1, r[:, 1, 1], 0.0)
    t["y0_priv"] = r[:, 0, 0]
    t["fail"] = np.where(A == 1, r[:, 1, 5], r[:, 0, 5])
    return t


def fit_scores(tr, te_X, cols, cls, seed, extras=True):
    """All score functions of one (feature set, model class). te_X: dict name->DataFrame."""
    X, A, Y = tr[list(cols)].to_numpy(float), tr["A"].to_numpy(), tr["Y"].to_numpy(float)
    g = tr["regime"].to_numpy()
    m0, m1, info = L.fit_arms(X, A, Y, g, cls, seed)
    models = {"m0": m0, "m1": m1, "cfg0": info["m0"]["config"], "cfg1": info["m1"]["config"]}
    if extras:
        s, _ = L.fit_s(X, A, Y, g, cls, seed)
        dr, _ = L.fit_dr(X, A, Y, g, cls, seed, models["cfg0"], models["cfg1"])
        Ap = np.random.Generator(np.random.PCG64(seed + 99)).permutation(A)
        p0, p1, _ = L.fit_arms(X, Ap, Y, g, cls, seed + 50)
        m0f, _ = L.cv_fit(X, tr["y0_priv"].to_numpy(float), g, cls, seed + 60)
        md, _ = L.cv_fit(X[A == 1], tr["dose_obs"].to_numpy(float)[A == 1], g[A == 1], cls, seed + 70)
        models.update(s=s, dr=dr, p0=p0, p1=p1, m0f=m0f, md=md)
        if cls == "ridge":   # Reference-specification comparator: shallow untreated-outcome forest
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.impute import SimpleImputer
            from sklearn.pipeline import make_pipeline
            models["rf_ref"] = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                            RandomForestRegressor(n_estimators=100, max_depth=3, min_samples_leaf=10,
                                                                  random_state=seed + 11, n_jobs=1)).fit(X[A == 0], Y[A == 0])
    out = {}
    for name, frame in te_X.items():
        Z = frame[list(cols)].to_numpy(float)
        mu0, mu1 = m0.predict(Z), m1.predict(Z)
        sc = {"prog": mu0, "tben": mu0 - mu1, "tprog1": -mu1, "mu0": mu0, "mu1": mu1}
        if extras:
            dh = np.maximum(md.predict(Z), 1e-3)
            sc.update(sben=s.predict(Z, 0) - s.predict(Z, 1), dr=dr.predict(Z),
                      perm=p0.predict(Z) - p1.predict(Z), prog2x=m0f.predict(Z),
                      dosehat=dh, tben_per_dose=(mu0 - mu1) / dh)
            if "rf_ref" in models:
                sc["prog_rf_ref"] = models["rf_ref"].predict(Z)
        out[name] = sc
    return out, models


RANK_KINDS = ("prog", "tben", "tprog1", "sben", "dr", "perm", "prog2x", "tben_per_dose", "prog_rf_ref")


def eval_rankings(scores, P, C, tie, label):
    """Long-format rows for every ranking + analytic random + privileged references."""
    y0, y1, dose = P["y0"], P["y1"], P["dose"]
    rows = []
    dbar = dose.mean()
    refs = {"oracle_tau": C["y0"] - C["y1"], "oracle_prog": C["y0"], "oracle_invprog": -C["y0"],
            "oracle_tau_per_dose": (C["y0"] - C["y1"]) / np.maximum(C["dose"], 1e-3)}
    allsc = {**{k: v for k, v in scores.items() if k in RANK_KINDS}, **refs}
    base = {"never": y0.mean(), "always": y1.mean(), "dose_always": dbar, "n_eligible": len(y0)}
    for q in QS:
        rd, rdose = E.random_point(y0, y1, dose, q)
        rows.append({**label, "kind": "random", "match": "count", "q": q, "dur": rd, "dose": rdose, "cov": q, **base})
        rows.append({**label, "kind": "random", "match": "dose", "q": q, "dur": rd, "dose": rdose, "cov": q, **base})
    for kind, sc in allsc.items():
        fr = E.frontier(E.order_desc(sc, tie), y0, y1, dose)
        bd, bc = E.best_on_frontier(fr)
        for q in QS:
            d, ds, cv = E.at_count(fr, q)
            rows.append({**label, "kind": kind, "match": "count", "q": q, "dur": d, "dose": ds, "cov": cv, **base})
            d2, cv2, ok = E.at_dose(fr, q * dbar)
            rows.append({**label, "kind": kind, "match": "dose", "q": q, "dur": d2, "dose": q * dbar if ok else fr["dose"][-1],
                         "cov": cv2, **base})
        rows.append({**label, "kind": kind, "match": "best", "q": math.nan, "dur": bd, "dose": math.nan, "cov": bc, **base})
    return rows


def frontier_grid(scores, P, tie, grid=101):
    """Frontiers resampled on common dose and count grids (fractions of always-treat)."""
    y0, y1, dose = P["y0"], P["y1"], P["dose"]
    out = {}
    u = np.linspace(0, 1, grid)
    for kind, sc in scores.items():
        fr = E.frontier(E.order_desc(sc, tie), y0, y1, dose)
        by_dose = np.array([E.at_dose(fr, x * dose.mean())[0] for x in u])
        by_count = np.interp(u, fr["count"], fr["dur"])
        dose_by_count = np.interp(u, fr["count"], fr["dose"])
        out[kind] = (by_count, by_dose, dose_by_count)
    return u, out


# - gates
def _regime_sums(values, regimes):
    ug, inv = np.unique(regimes, return_inverse=True)
    return np.bincount(inv, weights=values, minlength=len(ug))


def ltt_threshold(score, psi, regimes, delta=LTT_DELTA, slices=LTT_SLICES):
    """Learn-then-Test fixed-sequence certification on development calibration
    data.  Slices are calibration-score quantile bins, tested from the highest
    scores downward.  H0_j: mean benefit of slice j <= 0, one-sided t test on
    regime-level sums of the unbiased AIPW pseudo-outcome (regimes are the
    independent units).  Returns the lower edge of the last certified slice
    (+inf when the top slice is not certified; -inf when all are).
    Guarantee (assumptions: calibration and deployment regimes exchangeable;
    known randomisation probability; t approximation for regime sums):
    P(some selected slice has non-positive mean benefit) <= delta."""
    from scipy import stats
    edges = np.quantile(score, np.linspace(0, 1, slices + 1))
    n_reg = len(np.unique(regimes))
    thr, certified, detail = math.inf, 0, []
    for j in range(slices - 1, -1, -1):
        lo, hi = edges[j], edges[j + 1]
        inb = (score >= lo) & ((score <= hi) if j == slices - 1 else (score < hi))
        z = _regime_sums(np.where(inb, psi, 0.0), regimes)
        se = z.std(ddof=1) / math.sqrt(n_reg)
        t = z.mean() / se if se > 0 else 0.0
        p = float(stats.t.sf(t, n_reg - 1))
        detail.append({"slice": j, "lo": float(lo), "n": int(inb.sum()), "t": float(t), "p": p})
        if p <= delta:
            thr, certified = (lo if j > 0 else -math.inf), certified + 1
        else:
            break
    return thr, {"certified_slices": certified, "tests": detail}


def isotonic_recal(score, psi):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(score, psi)


def conformal_q(resid, level):
    n = len(resid)
    k = min(n, int(math.ceil((n + 1) * level)))
    return float(np.sort(np.abs(resid))[k - 1])


class OOD:
    """Split-conformal Mahalanobis novelty p-value on pre-action features."""

    def __init__(self, Xtr, Xcal):
        self.med = np.nanmedian(Xtr, axis=0)
        Z = np.where(np.isfinite(Xtr), Xtr, self.med)
        self.mu = Z.mean(axis=0)
        cov = np.cov(Z, rowvar=False)
        cov += 1e-3 * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
        self.inv = np.linalg.inv(cov)
        self.cal = np.sort(self.dist(Xcal))

    def dist(self, X):
        bad = ~np.isfinite(X).all(axis=1)
        D = np.where(np.isfinite(X), X, self.med) - self.mu
        d = np.einsum("ij,jk,ik->i", D, self.inv, D)
        d[bad] = np.inf
        return d

    def pvalue(self, X):
        d = self.dist(X)
        ge = len(self.cal) - np.searchsorted(self.cal, d, side="left")
        return (ge + 1) / (len(self.cal) + 1)


def fit_gates(tr, cal, cols, cls, models, seed, boot=200):
    """Freeze every abstention rule from development data only (train + calibration)."""
    Xc = cal[list(cols)].to_numpy(float)
    Ac, Yc, gc = cal["A"].to_numpy(), cal["Y"].to_numpy(float), cal["regime"].to_numpy()
    mu0c, mu1c = models["m0"].predict(Xc), models["m1"].predict(Xc)
    sc = mu0c - mu1c
    psi = L.aipw_pseudo(Yc, Ac, mu0c, mu1c)
    thr, info = ltt_threshold(sc, psi, gc)
    gates = {"ltt_thr": thr, "ltt_info": info, "iso": isotonic_recal(sc, psi),
             "q0": conformal_q((Yc - mu0c)[Ac == 0], CONF_LEVEL), "q1": conformal_q((Yc - mu1c)[Ac == 1], CONF_LEVEL),
             "ood": OOD(tr[list(cols)].to_numpy(float), Xc), "cols": list(cols), "cls": cls,
             "cal_psi_mean": float(psi.mean())}
    X, A, Y, g = tr[list(cols)].to_numpy(float), tr["A"].to_numpy(), tr["Y"].to_numpy(float), tr["regime"].to_numpy()
    # regime-cluster bootstrap refits with the selected configurations (fitted once, reused for every population)
    r = np.random.Generator(np.random.PCG64(int(seed) + 500))
    ug = np.unique(g)
    by = [np.flatnonzero(g == u) for u in ug]
    bm = []
    while len(bm) < boot:
        ix = np.concatenate([by[j] for j in r.integers(0, len(ug), size=len(ug))])
        if len(np.unique(A[ix])) != 2:
            continue
        sb = int(seed) + 1000 + len(bm)
        a0, _ = L.cv_fit(X[ix][A[ix] == 0], Y[ix][A[ix] == 0], None, cls, sb, fixed=models["cfg0"])
        a1, _ = L.cv_fit(X[ix][A[ix] == 1], Y[ix][A[ix] == 1], None, cls, sb + 1, fixed=models["cfg1"])
        bm.append((a0, a1))
    gates["boot_models"] = bm
    return gates


def _boot_q(gates, Z):
    preds = np.stack([a0.predict(Z) - a1.predict(Z) for a0, a1 in gates["boot_models"]])
    return np.quantile(preds, BOOT_Q, axis=0)


def apply_gates(gates, models, te, recal_thr=None):
    """0/1 selections on a test table (pure abstention: no capacity cap)."""
    Z = te[gates["cols"]].to_numpy(float)
    mu0, mu1 = models["m0"].predict(Z), models["m1"].predict(Z)
    s = mu0 - mu1
    ok = np.isfinite(s)
    sel = {"point": ok & (s > 0),
           "boot_q10": ok & (_boot_q(gates, Z) > 0),
           "iso": ok & (gates["iso"].predict(np.where(ok, s, 0.0)) > 0),
           "ltt": ok & (s >= gates["ltt_thr"]),
           "conf_ite": ok & (((mu0 - gates["q0"]) - (mu1 + gates["q1"])) > 0)}
    pv = gates["ood"].pvalue(Z)
    sel["ltt_ood"] = sel["ltt"] & (pv >= OOD_ALPHA)
    sel["point_ood"] = sel["point"] & (pv >= OOD_ALPHA)
    if recal_thr is not None:
        sel["ltt_recal"] = ok & (s >= recal_thr)
    sel["never"] = np.zeros(len(s), bool)
    sel["always"] = np.ones(len(s), bool)
    return sel, s, pv


def calibration_stats(score, tauP, bins=10):
    """Calibration of benefit predictions against independent-bank history means."""
    ok = np.isfinite(score)
    s, t = score[ok], tauP[ok]
    slope, icpt = np.polyfit(s, t, 1) if np.ptp(s) > 0 else (math.nan, math.nan)
    edges = np.quantile(s, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(s[m].mean() - t[m].mean())
    return {"cal_slope": float(slope), "cal_intercept": float(icpt), "cal_ece": float(ece),
            "mean_pred": float(s.mean()), "mean_true": float(t.mean()),
            "rmse_to_bankmean": float(np.sqrt(np.mean((s - t) ** 2)))}


def cohort_eval(tr_all, cal, te, P, C, pairsP, tie, cohort, sizes, fsets, classes, gate_sizes=(256,), boot=200,
                want_frontier=False, extra_tests=None):
    """Frozen per-cohort analysis.  te: eligible test histories; P/C: bank means;
    extra_tests: {name: (te_x, P_x, C_x, pairs_x, tie_x, recal_table_or_None)} evaluated with
    the SAME frozen models/gates (deployment-shift or transfer populations).
    Returns dict of row lists."""
    out = {"rank": [], "gate": [], "cal": [], "front": [], "fit": []}
    for n in sizes:
        tr = tr_all[tr_all["regime"] < n].reset_index(drop=True)
        for fs, cols in fsets:
            for cls in classes:
                seed = 100000 * (cohort + 1) + 10 * n + (0 if cls == "ridge" else 3) + (0 if fs == "F6" else 5)
                tests = {"test": te}
                if extra_tests:
                    tests.update({k: v[0] for k, v in extra_tests.items()})
                sc, models = fit_scores(tr, tests, cols, cls, seed)
                lab = {"cohort": cohort, "n_train": n, "fs": fs, "cls": cls, "train_eligible": len(tr), "pop": "test"}
                out["fit"].append({**lab, "cfg0": str(models["cfg0"]), "cfg1": str(models["cfg1"])})
                out["rank"] += eval_rankings(sc["test"], P, C, tie, lab)
                out["cal"].append({**lab, **calibration_stats(sc["test"]["tben"], P["y0"] - P["y1"])})
                if want_frontier:
                    refs = {"oracle_tau": C["y0"] - C["y1"], "oracle_prog": C["y0"]}
                    u, fr = frontier_grid({**{k: sc["test"][k] for k in ("prog", "tben", "tprog1", "perm")}, **refs}, P, tie)
                    for kind, (bc, bd, dc) in fr.items():
                        for i in range(len(u)):
                            out["front"].append({**lab, "kind": kind, "u": float(u[i]), "dur_by_count": float(bc[i]),
                                                 "dur_by_dose": float(bd[i]), "dose_by_count": float(dc[i])})
                gates = None
                if n in gate_sizes and cal is not None:
                    gates = fit_gates(tr, cal, cols, cls, models, seed, boot=boot)
                    sel, s_, pv = apply_gates(gates, models, te)
                    for gname, m in sel.items():
                        out["gate"].append({**lab, "gate": gname, "ltt_certified": gates["ltt_info"]["certified_slices"],
                                            "ltt_thr": gates["ltt_thr"], "ood_reject_frac": float(np.mean(pv < OOD_ALPHA)),
                                            **E.gate_metrics(m, P, C, pairsP)})
                for name, (te_x, P_x, C_x, pairs_x, tie_x, recal) in (extra_tests or {}).items():
                    labx = {**lab, "pop": name}
                    out["rank"] += eval_rankings(sc[name], P_x, C_x, tie_x, labx)
                    out["cal"].append({**labx, **calibration_stats(sc[name]["tben"], P_x["y0"] - P_x["y1"])})
                    if gates is not None:
                        rthr, rcert = None, math.nan
                        if recal is not None:
                            Xr = recal[list(cols)].to_numpy(float)
                            m0r, m1r = models["m0"].predict(Xr), models["m1"].predict(Xr)
                            okr = np.isfinite(m0r - m1r)
                            psi = L.aipw_pseudo(recal["Y"].to_numpy(float), recal["A"].to_numpy(), m0r, m1r)
                            rthr, rinfo = ltt_threshold((m0r - m1r)[okr], psi[okr], recal["regime"].to_numpy()[okr])
                            rcert = rinfo["certified_slices"]
                        sel, s_, pv = apply_gates(gates, models, te_x, recal_thr=rthr)
                        for gname, m in sel.items():
                            out["gate"].append({**labx, "gate": gname, "ltt_certified": gates["ltt_info"]["certified_slices"],
                                                "ltt_thr": gates["ltt_thr"], "recal_certified": rcert,
                                                "ood_reject_frac": float(np.mean(pv < OOD_ALPHA)),
                                                **E.gate_metrics(m, P_x, C_x, pairs_x)})
    return out
