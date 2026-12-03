"""D1 - Wilson-Cowan DEVELOPMENT notebook (seed stages 10-13; never reused for confirmation).
 D. step-refinement adequacy of the discrete simulator
 E. opportunity structure with privileged references (large reference population)
 F. privileged-label feature ceilings (F6 vs F13)
 G. operational target-fair learner suite on development cohorts
 H. scan of candidate deployment-shift conditions
Everything here is development evidence used to freeze the confirmatory protocol.
"""
import json, math, os, sys, time, traceback
import numpy as np, pandas as pd
OUT = "/kaggle/working/d1"; os.makedirs(OUT, exist_ok=True)
from optoalloc import wc, popgen, suite, evalpol as E, learners as L
from optoalloc.features import F6, F13
SEED = 261116
R = {"kernel": KERNEL_SLUG, "package_sha256": PACKAGE_SHA256, "main_sha256": MAIN_SHA256, "stage": "development"}
T0 = time.time()
def save():
    R["elapsed_s"] = time.time() - T0
    json.dump(R, open(f"{OUT}/D1_RESULT.json", "w"), indent=1, default=float)
def sect(name):
    print(f"\n===== {name}  (t={time.time()-T0:.0f}s) =====", flush=True)

# - D. step refinement
sect("D step refinement")
try:
    setups = {s: wc.Setup(s) for s in (1, 2, 4)}
    agg = lambda z, k: z.reshape(-1, k, 2).sum(axis=1) / math.sqrt(k)
    rows = []
    for reg in range(300):
        par = wc.draw_parameters(wc.rng_stream(SEED, wc.S_PARAM, 12, 0, 0, reg))
        for hi in range(2):
            zf = wc.rng_stream(SEED, wc.S_PRE, 12, 0, 0, reg, hi).standard_normal((setups[4].n, 2))
            zfut = wc.rng_stream(SEED, wc.S_FUT, 12, 0, 0, reg, hi, 1).standard_normal((4, setups[4].T - setups[4].n, 2))
            for s, st in setups.items():
                sc = par[8] / math.sqrt(st.h)
                pre = wc.history_prefix(st, par, agg(zf, 4 // s) * sc, None, wc.NOMINAL)
                rec = {"regime": reg, "history": hi, "sub": s, "E": pre["E"], "I": pre["I"], "eligible": pre["eligible"]}
                if pre["eligible"]:
                    ef = np.stack([agg(zfut[f], 4 // s) for f in range(4)]) * sc
                    res = wc.history_bank(st, par, pre, ef, None, wc.NOMINAL)
                    for f in range(4):
                        rows.append({**rec, "future": f, "y0": res[f, 0, 0], "y1": res[f, 1, 0], "dose": res[f, 1, 1]})
                else:
                    rows.append({**rec, "future": -1, "y0": np.nan, "y1": np.nan, "dose": np.nan})
    D = pd.DataFrame(rows); D.to_csv(f"{OUT}/refinement_rows.csv", index=False)
    piv = D[D.future >= 0].pivot_table(index=["regime", "history", "future"], columns="sub", values=["y0", "y1", "dose"])
    elig = D.drop_duplicates(["regime", "history", "sub"]).pivot(index=["regime", "history"], columns="sub", values="eligible")
    ref = {"histories": int(len(elig)), "eligibility_agreement_1v4": float((elig[1] == elig[4]).mean()),
           "eligibility_agreement_2v4": float((elig[2] == elig[4]).mean())}
    both = piv.dropna()
    for s in (1, 2):
        tau_s, tau_4 = both["y0"][s] - both["y1"][s], both["y0"][4] - both["y1"][4]
        g = pd.DataFrame({"d": tau_s - tau_4, "reg": both.index.get_level_values(0)}).groupby("reg")["d"].mean()
        ref[f"sub{s}_vs_4"] = {
            "pairs": int(len(both)), "y0_mean_diff": float((both["y0"][s] - both["y0"][4]).mean()),
            "y1_mean_diff": float((both["y1"][s] - both["y1"][4]).mean()),
            "y0_frac_within_0.25": float(((both["y0"][s] - both["y0"][4]).abs() <= 0.25).mean()),
            "y1_frac_within_0.25": float(((both["y1"][s] - both["y1"][4]).abs() <= 0.25).mean()),
            "ate_diff_mean": float(g.mean()), "ate_diff_se_regime": float(g.std(ddof=1) / math.sqrt(len(g))),
            "dose_mean_diff": float((both["dose"][s] - both["dose"][4]).mean()),
            "tau_corr": float(np.corrcoef(tau_s, tau_4)[0, 1])}
    for s in (1, 2, 4):
        ref[f"sub{s}_means"] = {"y0": float(both["y0"][s].mean()), "y1": float(both["y1"][s].mean()), "dose": float(both["dose"][s].mean())}
    R["refinement"] = ref
except Exception as exc:
    R["refinement"] = {"status": "failed", "error": repr(exc), "trace": traceback.format_exc()[-2000:]}
print(json.dumps(R["refinement"], indent=1, default=float)); save()

# -- E. opportunity structure
sect("E opportunity structure")
hist, banks = popgen.generate(SEED, 10, 0, "ref", 3000, 4, [(wc.BANK_P, 16), (wc.BANK_C, 16)], n_jobs=4)
el = hist["eligible"].to_numpy()
he = hist.loc[el].reset_index(drop=True)
P = popgen.bank_means(banks[wc.BANK_P][el]); C = popgen.bank_means(banks[wc.BANK_C][el])
pairsP = banks[wc.BANK_P][el]
tie = wc.rng_stream(SEED, wc.S_TIES, 10, 0).random(len(he))
tauP, tauC = P["y0"] - P["y1"], C["y0"] - C["y1"]
yP = pairsP[:, :, :, 0].astype(float)
opp = {"regimes": 3000, "histories": int(len(hist)), "eligible": int(el.sum()), "eligible_fraction": float(el.mean()),
       "eligible_regimes": int(he["regime"].nunique()), "fail_any": float(np.nansum(P["fail"])),
       "never": float(P["y0"].mean()), "always": float(P["y1"].mean()), "ate": float(tauP.mean()),
       "dose_always": float(P["dose"].mean()), "censored_frac_untreated": float((yP[:, :, 0] >= 10.0).mean()),
       "censored_frac_treated": float((yP[:, :, 1] >= 10.0).mean()),
       "pair_prolong_gt0.25": float(((yP[:, :, 1] - yP[:, :, 0]) > 0.25).mean()),
       "pair_shorten_gt0.25": float(((yP[:, :, 1] - yP[:, :, 0]) < -0.25).mean()),
       "pair_equal": float((yP[:, :, 1] == yP[:, :, 0]).mean()),
       "tau_crossbank_corr": float(np.corrcoef(tauP, tauC)[0, 1]),
       "cov_tau_crossbank(=var true tau)": float(np.cov(tauP, tauC)[0, 1]),
       "cov_mu0_crossbank(=var true mu0)": float(np.cov(P["y0"], C["y0"])[0, 1]),
       "cov_mu0_tau_cross": float(0.5 * (np.cov(P["y0"], tauC)[0, 1] + np.cov(C["y0"], tauP)[0, 1])),
       "frac_tauC_negative": float((tauC < 0).mean()), "harm_crossbank_mean(-tauP|tauC<0)": float((-tauP[tauC < 0]).mean()),
       "tau_quantiles_C": [float(v) for v in np.quantile(tauC, [0.05, 0.25, 0.5, 0.75, 0.95])],
       "dose_quantiles": [float(v) for v in np.quantile(P["dose"], [0.05, 0.25, 0.5, 0.75, 0.95])],
       "zero_dose_frac": float((P["dose"] < 1e-6).mean()), "recur0": float(P["recur0"].mean()), "recur1": float(P["recur1"].mean()),
       "active_time0": float(P["act0"].mean()), "active_time1": float(P["act1"].mean())}
v_mu0, v_tau = opp["cov_mu0_crossbank(=var true mu0)"], opp["cov_tau_crossbank(=var true tau)"]
opp["true_corr_mu0_tau"] = float(opp["cov_mu0_tau_cross"] / math.sqrt(max(v_mu0 * v_tau, 1e-12)))
# regime-level share of benefit heterogeneity
g = he["regime"].to_numpy()
df = pd.DataFrame({"g": g, "tP": tauP, "tC": tauC})
gm = df.groupby("g").mean()
opp["between_regime_var_tau"] = float(np.cov(gm["tP"], gm["tC"])[0, 1])
rows = suite.eval_rankings({}, P, C, tie, {"pop": "ref"})
ER = pd.DataFrame(rows); ER.to_csv(f"{OUT}/opportunity_reference_rankings.csv", index=False)
print(ER[ER.match != "best"].pivot_table(index="kind", columns=["match", "q"], values="dur").round(4))
R["opportunity"] = opp
print(json.dumps(opp, indent=1, default=float)); save()
he_out = he.copy()
for k in ("y0", "y1", "dose", "act0", "act1"):
    he_out[f"P_{k}"] = P[k]; he_out[f"C_{k}"] = C[k]
he_out.to_csv(f"{OUT}/ref_population_history_means.csv.gz", index=False)

# what privileged quantities explain benefit?  (diagnostic only)
sect("E2 privileged drivers")
try:
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    half = he["regime"].to_numpy() < 1500
    drivers = {}
    sets = {"params": ["p_a", "p_b", "p_c", "p_taux", "p_tauy", "p_P", "p_Q", "p_na"], "state": ["E", "I"],
            "params+state": ["p_a", "p_b", "p_c", "p_taux", "p_tauy", "p_P", "p_Q", "p_na", "E", "I"],
            "F6": list(F6), "F13": list(F13), "params+state+F13": ["p_a", "p_b", "p_c", "p_taux", "p_tauy", "p_P", "p_Q", "p_na", "E", "I", *F13]}
    for name, cols in sets.items():
        X = he[cols].to_numpy(float)
        rec = {}
        sc = {}
        for tgt, yC, yPv in (("tau", tauC, tauP), ("mu0", C["y0"], P["y0"]), ("dose", C["dose"], P["dose"])):
            m = HGB(learning_rate=0.05, max_depth=4, max_iter=400, min_samples_leaf=20, l2_regularization=1.0, random_state=1).fit(X[half], yC[half])
            pr = m.predict(X[~half]); sc[tgt] = pr
            # R2 against an independent noisy bank mean, relative to the reliable (cross-bank) variance
            cov_true = np.cov(yPv[~half], yC[~half])[0, 1]
            rec[f"explained_share_{tgt}"] = float(np.cov(pr, yPv[~half])[0, 1] ** 2 / max(np.var(pr) * cov_true, 1e-12))
        Ph = {k: v[~half] for k, v in P.items()}
        y0, y1, ds = Ph["y0"], Ph["y1"], Ph["dose"]
        for q in (0.25, 0.5):
            rd, _ = E.random_point(y0, y1, ds, q)
            for tgt, s_ in (("tau", sc["tau"]), ("mu0", sc["mu0"])):
                fr = E.frontier(E.order_desc(s_, tie[~half]), y0, y1, ds)
                rec[f"gain_vs_random_count_q{q}_{tgt}"] = float(rd - E.at_count(fr, q)[0])
                rec[f"gain_vs_random_dose_q{q}_{tgt}"] = float(rd - E.at_dose(fr, q * ds.mean())[0])
        drivers[name] = rec
    R["privileged_label_ceilings"] = drivers
    print(pd.DataFrame(drivers).T.round(4).to_string())
except Exception as exc:
    R["privileged_label_ceilings"] = {"status": "failed", "error": repr(exc), "trace": traceback.format_exc()[-2000:]}
save()

# -- G. operational learners (dev cohorts)
sect("G operational learners on development cohorts")
NCOH, SIZES = 6, (64, 256, 1024)
data = {}
for c in range(NCOH):
    tr_h, tr_b = popgen.generate(SEED, 11, c, "train", 1024, 4, [(wc.BANK_ASSIGNED, 1)], n_jobs=4)
    ca_h, ca_b = popgen.generate(SEED, 11, c, "cal", 256, 4, [(wc.BANK_ASSIGNED, 1)], n_jobs=4)
    te_h, te_b = popgen.generate(SEED, 11, c, "test", 256, 4, [(wc.BANK_P, 16), (wc.BANK_C, 16)], n_jobs=4)
    data[c] = (suite.assigned_table(tr_h, tr_b[wc.BANK_ASSIGNED]), suite.assigned_table(ca_h, ca_b[wc.BANK_ASSIGNED]), te_h, te_b)
    print("generated cohort", c, f"t={time.time()-T0:.0f}s", flush=True)

def run_cohort(c, pack):
    import numba; numba.set_num_threads(1)
    tr_all, cal, te_h, te_b = pack
    el = te_h["eligible"].to_numpy()
    te = te_h.loc[el].reset_index(drop=True)
    P = popgen.bank_means(te_b[wc.BANK_P][el]); C = popgen.bank_means(te_b[wc.BANK_C][el])
    tie = wc.rng_stream(SEED, wc.S_TIES, 11, c).random(len(te))
    rows, grows, crow = [], [], []
    for n in SIZES:
        tr = tr_all[tr_all["regime"] < n].reset_index(drop=True)
        for fs, cols in (("F6", F6), ("F13", F13)):
            for cls in ("ridge", "gbm"):
                seed = 1000 * c + n + (0 if fs == "F6" else 7) + (0 if cls == "ridge" else 13)
                sc, models = suite.fit_scores(tr, {"test": te}, cols, cls, seed)
                lab = {"cohort": c, "n_train": n, "fs": fs, "cls": cls, "train_eligible": len(tr)}
                rows += suite.eval_rankings(sc["test"], P, C, tie, lab)
                crow.append({**lab, **suite.calibration_stats(sc["test"]["tben"], P["y0"] - P["y1"])})
                if n == 256:
                    gates = suite.fit_gates(tr, cal, cols, cls, models, seed, boot=50)
                    sel, s, pv = suite.apply_gates(gates, models, te)
                    for gname, m in sel.items():
                        grows.append({**lab, "gate": gname, "ltt_certified": gates["ltt_info"]["certified_slices"],
                                      **E.gate_metrics(m, P, C, te_b[wc.BANK_P][el])})
    return rows, grows, crow

from joblib import Parallel, delayed
res = Parallel(n_jobs=4, backend="loky")(delayed(run_cohort)(c, data[c]) for c in range(NCOH))
RK = pd.DataFrame([r for x in res for r in x[0]]); RK.to_csv(f"{OUT}/dev_rankings.csv", index=False)
GT = pd.DataFrame([r for x in res for r in x[1]]); GT.to_csv(f"{OUT}/dev_gates.csv", index=False)
CS = pd.DataFrame([r for x in res for r in x[2]]); CS.to_csv(f"{OUT}/dev_calibration.csv", index=False)
rnd = RK[RK.kind == "random"].set_index(["cohort", "n_train", "fs", "cls", "match", "q"])["dur"]
K = RK[(RK.kind != "random") & (RK.match != "best")].copy()
K["gain_vs_random"] = [rnd.loc[(r.cohort, r.n_train, r.fs, r.cls, r.match, r.q)] - r.dur for r in K.itertuples()]
summ = K.groupby(["match", "q", "n_train", "fs", "cls", "kind"])["gain_vs_random"].agg(["mean", "sem"]).reset_index()
summ.to_csv(f"{OUT}/dev_gain_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
for match in ("count", "dose"):
    t = summ[(summ.match == match) & (summ.q == 0.5)].pivot_table(index=["fs", "cls", "kind"], columns="n_train", values="mean")
    print(f"\nGain vs random (model s; positive = shorter duration), {match}-matched, q=0.5, mean of {NCOH} dev cohorts\n", t.round(4).to_string())
# benefit-minus-prognosis contrasts
piv = K.pivot_table(index=["cohort", "n_train", "fs", "cls", "match", "q"], columns="kind", values="dur")
con = pd.DataFrame({"tben_minus_prog": piv["tben"] - piv["prog"], "sben_minus_prog": piv["sben"] - piv["prog"],
                    "dr_minus_prog": piv["dr"] - piv["prog"], "tben_minus_prog2x": piv["tben"] - piv["prog2x"],
                    "perm_minus_random_gain": -(piv["perm"])}).reset_index()
cs = con.groupby(["match", "q", "n_train", "fs", "cls"])[["tben_minus_prog", "sben_minus_prog", "dr_minus_prog", "tben_minus_prog2x"]].agg(["mean", "sem"])
cs.to_csv(f"{OUT}/dev_contrast_summary.csv")
print("\nContrasts (negative favours benefit target), q=0.5\n", cs.xs(0.5, level="q").round(4).to_string())
print("\nGates (n=256), mean over dev cohorts\n", GT.groupby(["fs", "cls", "gate"])[["coverage", "duration", "dose", "selected_mean_benefit", "harm", "missed_benefit", "selected_harmful_fraction", "ltt_certified"]].mean().round(4).to_string())
print("\nCalibration\n", CS.groupby(["n_train", "fs", "cls"])[["cal_slope", "cal_intercept", "cal_ece", "mean_pred", "mean_true"]].mean().round(3).to_string())
R["dev_cohorts"] = {"cohorts": NCOH, "sizes": SIZES}
save()

#--- H. shift scan
sect("H shift scan")
CONDS = {"nominal": {}, "noise005": {"noise_sd": 0.05}, "noise010": {"noise_sd": 0.10}, "delay010": {"delay_steps": 10},
         "delay025": {"delay_steps": 25}, "missing010": {"missing_p": 0.10}, "sgain075": {"sensor_gain": 0.75},
         "sgain125": {"sensor_gain": 1.25}, "again075": {"actuator_gain": 0.75}, "again125": {"actuator_gain": 1.25},
         "drift002": {"drift": 0.02}, "widen150": {"param": {"widen": 1.5}}, "dP+02": {"param": {"dP": 0.2}},
         "dP-02": {"param": {"dP": -0.2}}, "tau110": {"param": {"tau_scale": 1.1}}}
srows = []
for name, kw in CONDS.items():
    sh = wc.shift_cfg(**kw)
    h_, b_ = popgen.generate(SEED, 13, 0, "test", 192, 4, [(wc.BANK_P, 8), (wc.BANK_C, 8)], shift=sh, n_jobs=4)
    el_ = h_["eligible"].to_numpy()
    P_ = popgen.bank_means(b_[wc.BANK_P][el_]); C_ = popgen.bank_means(b_[wc.BANK_C][el_])
    tie_ = wc.rng_stream(SEED, wc.S_TIES, 13, 0).random(int(el_.sum()))
    rr = pd.DataFrame(suite.eval_rankings({}, P_, C_, tie_, {}))
    g = lambda kind, match, q: float(rr[(rr.kind == kind) & (rr.match == match) & (rr.q == q)]["dur"].iloc[0])
    srows.append({"condition": name, "eligible_frac": float(el_.mean()), "never": float(P_["y0"].mean()), "always": float(P_["y1"].mean()),
                  "ate": float((P_["y0"] - P_["y1"]).mean()), "dose_always": float(P_["dose"].mean()),
                  "frac_tauC_neg": float(((C_["y0"] - C_["y1"]) < 0).mean()),
                  "oracle_tau_gain_q50": g("random", "count", 0.5) - g("oracle_tau", "count", 0.5),
                  "oracle_prog_gain_q50": g("random", "count", 0.5) - g("oracle_prog", "count", 0.5),
                  "log_rms_mean": float(h_.loc[el_, "log_rms"].mean()), "fail": float(np.nansum(P_["fail"]))})
    print(srows[-1], flush=True)
pd.DataFrame(srows).to_csv(f"{OUT}/shift_scan.csv", index=False)
R["shift_scan"] = srows
save()
print("D1 COMPLETE", f"t={time.time()-T0:.0f}s")
