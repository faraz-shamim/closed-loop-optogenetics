"""Target-fair learners (Kaggle-only execution).

Every regression, whatever its target, is fitted by the same routine
`cv_fit(X, y, groups, cls)`: identical preprocessing, identical fixed
hyper-parameter grid, identical regime-grouped 4-fold selection criterion
(regime-averaged squared error).  A model class is 'ridge' or 'gbm'.

Benefit means duration(0) - duration(1); positive favours enabling.
"""
from __future__ import annotations

import numpy as np

RIDGE_GRID = (0.1, 1.0, 10.0, 100.0)
GBM_LR = (0.03, 0.1)
GBM_DEPTH = (2, 3)
GBM_ITERS = (100, 300)
GBM_FIXED = dict(min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, max_bins=64)
PROPENSITY = 0.5


def _folds(groups, seed, k=4):
    """Deterministic regime-grouped folds (hash-free: seeded permutation of regimes)."""
    ug = np.unique(groups)
    perm = np.random.Generator(np.random.PCG64(int(seed))).permutation(len(ug))
    fold_of = {g: int(i % k) for i, g in zip(np.argsort(perm), ug)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.flatnonzero(f != j), np.flatnonzero(f == j)) for j in range(k)]


def _group_mse(err2, groups):
    ug, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, weights=err2)
    c = np.bincount(inv)
    return float(np.mean(s / c))


class RidgeModel:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, y):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               StandardScaler(), Ridge(alpha=self.alpha)).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


class GbmModel:
    def __init__(self, lr, depth, iters, seed):
        self.lr, self.depth, self.iters, self.seed = lr, depth, iters, seed

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.m = HistGradientBoostingRegressor(learning_rate=self.lr, max_depth=self.depth,
                                               max_iter=self.iters, random_state=self.seed, **GBM_FIXED).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)

    def staged(self, X):
        return self.m.staged_predict(X)


def cv_fit(X, y, groups, cls, seed, fixed=None):
    """Grid-select by grouped CV then refit on all rows. Returns (model, info).
    `fixed` (a config) skips selection (used for bootstrap/cross-fitting refits)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if fixed is not None:
        model = RidgeModel(fixed["alpha"]) if cls == "ridge" else GbmModel(fixed["lr"], fixed["depth"], fixed["iters"], seed)
        return model.fit(X, y), {"config": fixed, "cv": None}
    folds = _folds(groups, seed)
    scores = {}
    if cls == "ridge":
        for alpha in RIDGE_GRID:
            err = np.empty(len(y))
            for tr, va in folds:
                err[va] = (RidgeModel(alpha).fit(X[tr], y[tr]).predict(X[va]) - y[va]) ** 2
            scores[(alpha,)] = _group_mse(err, groups)
        best = min(scores, key=lambda k: (scores[k], k))
        cfg = {"alpha": best[0]}
    elif cls == "gbm":
        for lr in GBM_LR:
            for depth in GBM_DEPTH:
                errs = {it: np.empty(len(y)) for it in GBM_ITERS}
                for tr, va in folds:
                    m = GbmModel(lr, depth, max(GBM_ITERS), seed).fit(X[tr], y[tr])
                    for it, pred in enumerate(m.staged(X[va]), start=1):
                        if it in errs:
                            errs[it][va] = (pred - y[va]) ** 2
                for it in GBM_ITERS:
                    scores[(lr, depth, it)] = _group_mse(errs[it], groups)
        best = min(scores, key=lambda k: (scores[k], k))
        cfg = {"lr": best[0], "depth": best[1], "iters": best[2]}
    else:
        raise ValueError(cls)
    model, _ = cv_fit(X, y, groups, cls, seed, fixed=cfg)
    return model, {"config": cfg, "cv": {str(k): v for k, v in scores.items()}, "cv_best": scores[best]}


def fit_arms(X, A, Y, groups, cls, seed):
    """Arm-specific outcome models with the common routine (the T-learner pair).
    m0 is simultaneously THE prognosis model: prognosis and T-benefit rankings
    differ only by the additional use of m1."""
    m0, i0 = cv_fit(X[A == 0], Y[A == 0], groups[A == 0], cls, seed + 1)
    m1, i1 = cv_fit(X[A == 1], Y[A == 1], groups[A == 1], cls, seed + 2)
    return m0, m1, {"m0": i0, "m1": i1}


def fit_s(X, A, Y, groups, cls, seed):
    """Single-model learner. ridge: main effects + treatment + interactions on
    standardised features (the reference-specification benefit learner); gbm: treatment as a feature."""
    if cls == "ridge":
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        prep = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        # The reference specification refits the transform inside folds; the transform uses no outcomes, and the
        # same grid/criterion is applied here.  Folds refit the transform as well.
        def design(Z, a):
            return np.column_stack((Z, a, Z * a[:, None]))

        class S:
            def __init__(self, alpha):
                self.alpha = alpha

            def fit(self, X, A, Y):
                from sklearn.linear_model import Ridge
                from sklearn.base import clone
                self.prep = clone(prep).fit(X)
                self.reg = Ridge(alpha=self.alpha).fit(design(self.prep.transform(X), A.astype(float)), Y)
                return self

            def predict(self, X, arm):
                Z = self.prep.transform(X)
                return self.reg.predict(design(Z, np.full(len(Z), float(arm))))

        folds = _folds(groups, seed + 3)
        scores = {}
        for alpha in RIDGE_GRID:
            err = np.empty(len(Y))
            for tr, va in folds:
                s = S(alpha).fit(X[tr], A[tr], Y[tr])
                pred = np.where(A[va] == 1, s.predict(X[va], 1), s.predict(X[va], 0))
                err[va] = (pred - Y[va]) ** 2
            scores[alpha] = _group_mse(err, groups)
        best = min(scores, key=lambda k: (scores[k], k))
        return S(best).fit(X, A, Y), {"config": {"alpha": best}, "cv": scores, "factory": S}
    XA = np.column_stack((X, A.astype(float)))
    m, info = cv_fit(XA, Y, groups, cls, seed + 3)

    class SG:
        def predict(self, X, arm):
            return m.predict(np.column_stack((X, np.full(len(X), float(arm)))))
    return SG(), info


def aipw_pseudo(Y, A, mu0, mu1):
    """Unbiased benefit pseudo-outcome under known Bernoulli(0.5) assignment,
    for ANY fixed mu0/mu1: E[psi | X] = E[Y(0) - Y(1) | X]."""
    return (mu0 - mu1) + (1 - A) * (Y - mu0) / (1 - PROPENSITY) - A * (Y - mu1) / PROPENSITY


def fit_dr(X, A, Y, groups, cls, seed, cfg0, cfg1):
    """DR-learner (Kennedy 2023): regime-grouped cross-fitted nuisances with the
    T-learner's selected configurations, then the common routine on psi."""
    psi = np.empty(len(Y))
    for tr, va in _folds(groups, seed + 4):
        a = A[tr]
        m0, _ = cv_fit(X[tr][a == 0], Y[tr][a == 0], None, cls, seed + 5, fixed=cfg0)
        m1, _ = cv_fit(X[tr][a == 1], Y[tr][a == 1], None, cls, seed + 6, fixed=cfg1)
        psi[va] = aipw_pseudo(Y[va], A[va], m0.predict(X[va]), m1.predict(X[va]))
    return cv_fit(X, psi, groups, cls, seed + 7)


def cluster_bootstrap_benefit(X, A, Y, groups, Xnew, fit_predict, seed, B):
    """Regime-cluster bootstrap distribution of benefit predictions at Xnew.
    fit_predict(Xb, Ab, Yb, Xnew, seed_b) -> benefit predictions. Returns (B, n_new)."""
    r = np.random.Generator(np.random.PCG64(int(seed)))
    ug = np.unique(groups)
    by = [np.flatnonzero(groups == g) for g in ug]
    out = np.empty((B, len(Xnew)))
    b = 0
    tries = 0
    while b < B:
        tries += 1
        if tries > 5 * B:
            raise RuntimeError("bootstrap could not obtain both arms")
        draw = r.integers(0, len(ug), size=len(ug))
        ix = np.concatenate([by[j] for j in draw])
        if len(np.unique(A[ix])) != 2:
            continue
        out[b] = fit_predict(X[ix], A[ix], Y[ix], Xnew, int(seed) + 1000 + b)
        b += 1
    return out
