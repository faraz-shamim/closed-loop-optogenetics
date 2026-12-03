"""D2 - DEVELOPMENT (seed stages 14, 20-24; never reused for confirmation).
 A. Wilson-Cowan step refinement with the endpoint sampled on the published 1 ms grid
 B. Epileptor task construction: amplitude constant, a-priori controller, descriptive controller scan
 C. Epileptor numerical adequacy: step refinement + independent Euler-Maruyama solver
 D. Epileptor opportunity structure and privileged-label ceilings
 E. Frozen learner suite on Epileptor development cohorts
"""
import json, math, os, sys, time, traceback
import numpy as np, pandas as pd
OUT = "/kaggle/working/d2"; os.makedirs(OUT, exist_ok=True)
from optoalloc import wc, epi, popgen, suite, evalpol as E
from optoalloc.features import F6
SEED = 261116
R = {"kernel": KERNEL_SLUG, "package_sha256": PACKAGE_SHA256, "main_sha256": MAIN_SHA256, "stage": "development"}
T0 = time.time()
def save():
    R["elapsed_s"] = time.time() - T0
    json.dump(R, open(f"{OUT}/D2_RESULT.json", "w"), indent=1, default=float)
def sect(name):
    print(f"\n===== {name}  (t={time.time()-T0:.0f}s) =====", flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)

def refine_summary(D, subs, fine):
    piv = D[D.future >= 0].pivot_table(index=["regime", "history", "future"], columns="sub", values=["y0", "y1", "dose"])
    elig = D.drop_duplicates(["regime", "history", "sub"]).pivot(index=["regime", "history"], columns="sub", values="eligible")
    ref = {"histories": int(len(elig)), "eligible_fraction": {int(s): float(elig[s].mean()) for s in subs}}
    both = piv.dropna()
    ref["pairs_eligible_at_all_resolutions"] = int(len(both))
    for s in subs:
        tau = both["y0"][s] - both["y1"][s]
        g = pd.DataFrame({"y0": both["y0"][s], "y1": both["y1"][s], "tau": tau, "dose": both["dose"][s],
                          "reg": both.index.get_level_values(0)}).groupby("reg").mean()
        ref[f"sub{s}"] = {k: [float(g[k].mean()), float(g[k].std(ddof=1) / math.sqrt(len(g)))] for k in ("y0", "y1", "tau", "dose")}
        if s != fine:
            for k in ("y0", "y1"):
                d = both[k][s] - both[k][fine]
                gd = pd.DataFrame({"d": d, "reg": both.index.get_level_values(0)}).groupby("reg")["d"].mean()
                ref[f"sub{s}"][f"{k}_minus_fine"] = [float(gd.mean()), float(gd.std(ddof=1) / math.sqrt(len(gd)))]
                ref[f"sub{s}"][f"{k}_frac_within_0.25_of_fine"] = float((d.abs() <= 0.25).mean())
            dt_ = tau - (both["y0"][fine] - both["y1"][fine])
            gd = pd.DataFrame({"d": dt_, "reg": both.index.get_level_values(0)}).groupby("reg")["d"].mean()
            ref[f"sub{s}"]["ate_minus_fine"] = [float(gd.mean()), float(gd.std(ddof=1) / math.sqrt(len(gd)))]
    return ref

# - A. WC refinement (1 ms endpoint grid)
sect("A WC step refinement")
try:
    setups = {s: wc.Setup(s) for s in (1, 2, 4)}
    agg = lambda z, k: z.reshape(-1, k, z.shape[-1]).sum(axis=1) / math.sqrt(k)
    def wc_ref_chunk(regs):
        import numba; numba.set_num_threads(1)
        rows = []
        for reg in regs:
            par = wc.draw_parameters(wc.rng_stream(SEED, wc.S_PARAM, 14, 0, 0, reg))
            for hi in range(2):
                zf = wc.rng_stream(SEED, wc.S_PRE, 14, 0, 0, reg, hi).standard_normal((setups[4].n, 2))
                zfut = wc.rng_stream(SEED, wc.S_FUT, 14, 0, 0, reg, hi, 1).standard_normal((4, setups[4].T - setups[4].n, 2))
                for s, st in setups.items():
                    sc = par[8] / math.sqrt(st.h)
                    pre = wc.history_prefix(st, par, agg(zf, 4 // s) * sc, None, wc.NOMINAL)
                    rec = {"regime": reg, "history": hi, "sub": s, "eligible": pre["eligible"]}
                    if pre["eligible"]:
                        ef = np.stack([agg(zfut[f], 4 // s) for f in range(4)]) * sc
                        res = wc.history_bank(st, par, pre, ef, None, wc.NOMINAL)
                        for f in range(4):
                            rows.append({**rec, "future": f, "y0": res[f, 0, 0], "y1": res[f, 1, 0], "dose": res[f, 1, 1]})
                    else:
                        rows.append({**rec, "future": -1, "y0": np.nan, "y1": np.nan, "dose": np.nan})
        return rows
    from joblib import Parallel, delayed
    parts = Parallel(n_jobs=4)(delayed(wc_ref_chunk)(list(range(i, i + 20))) for i in range(0, 600, 20))
    D = pd.DataFrame([r for p in parts for r in p]); D.to_csv(f"{OUT}/wc_refinement_rows.csv", index=False)
    R["wc_refinement"] = refine_summary(D, (1, 2, 4), 4)
except Exception as exc:
    R["wc_refinement"] = {"status": "failed", "error": repr(exc), "trace": traceback.format_exc()[-2000:]}
print(json.dumps(R["wc_refinement"], indent=1, default=float)); save()

# - B. Epileptor task construction
sect("B Epileptor amplitude constant and controller scan")
WC_ACTIVE_RMS = math.exp(-2.76)        # mean log-RMS of the WC proxy among eligible D1 histories
rms = []
st1 = epi.Setup(2, 1.0)
for reg in range(60):
    par = epi.draw_parameters(wc.rng_stream(SEED, wc.S_PARAM, 20, 0, 0, reg))
    nb = epi.burn_samples(wc.rng_stream(SEED, epi.S_BURN, 20, 0, 0, reg, 0))
    pre = epi.history_prefix(st1, par, nb, wc.rng_stream(SEED, wc.S_PRE, 20, 0, 0, reg, 0).standard_normal((nb * 2, 4)))
    if pre["eligible"]:
        rms.append(float(np.sqrt(np.mean(pre["raw"][-2001:] ** 2))))
S_LFP = float(np.exp(np.mean(np.log(rms))) / WC_ACTIVE_RMS)
R["epi_s_lfp"] = {"eligible_histories": len(rms), "geometric_mean_rms": float(np.exp(np.mean(np.log(rms)))), "s_lfp": S_LFP,
                  "rule": "geometric-mean ictal high-passed proxy RMS over stage-20 histories divided by exp(-2.76)"}
S_LFP = float(f"{S_LFP:.3g}")           # frozen to three significant figures
R["epi_s_lfp"]["frozen_value"] = S_LFP
print(json.dumps(R["epi_s_lfp"], indent=1))
def epi_cfg(act=0.1, phase=math.pi):
    return {"model": "epi", "s_lfp": S_LFP, "act_scale": act, "phase": phase}
scan = []
for act in (0.05, 0.1, 0.2):
    for ph_name, ph in (("pi", math.pi), ("zero", 0.0)):
        h_, b_ = popgen.generate(SEED, 21, 0, "test", 120, 4, [(wc.BANK_P, 6), (wc.BANK_C, 6)], shift=epi_cfg(act, ph), sub=2, n_jobs=4, want_ext=False)
        el = h_["eligible"].to_numpy()
        P_ = popgen.bank_means(b_[wc.BANK_P][el]); C_ = popgen.bank_means(b_[wc.BANK_C][el])
        tie_ = wc.rng_stream(SEED, wc.S_TIES, 21, 0).random(int(el.sum()))
        rr = pd.DataFrame(suite.eval_rankings({}, P_, C_, tie_, {}))
        g = lambda kind, q=0.5: float(rr[(rr.kind == kind) & (rr.match == "count") & (rr.q == q)]["dur"].iloc[0])
        y = b_[wc.BANK_P][el][:, :, :, 0].astype(float)
        scan.append({"act_scale": act, "phase": ph_name, "eligible_frac": float(el.mean()), "never": float(P_["y0"].mean()),
                     "always": float(P_["y1"].mean()), "ate": float((P_["y0"] - P_["y1"]).mean()), "dose_always": float(P_["dose"].mean()),
                     "cens0": float((y[:, :, 0] >= 10).mean()), "cens1": float((y[:, :, 1] >= 10).mean()),
                     "pair_prolong": float(((y[:, :, 1] - y[:, :, 0]) > 0.25).mean()), "recur0": float(P_["recur0"].mean()), "recur1": float(P_["recur1"].mean()),
                     "oracle_tau_gain": g("random") - g("oracle_tau"), "oracle_prog_gain": g("random") - g("oracle_prog"), "fail": float(np.nansum(P_["fail"]))})
        print(scan[-1], flush=True)
pd.DataFrame(scan).to_csv(f"{OUT}/epi_controller_scan.csv", index=False)
R["epi_controller_scan"] = scan
R["epi_apriori_config"] = {"act_scale": 0.1, "phase": "pi", "rationale": "same digital controller as Wilson-Cowan; cap 3 x 0.1 = 0.3 current units; fixed before the scan"}
CFG = epi_cfg(0.1, math.pi)
save()

# - C. Epileptor numerical adequacy
sect("C Epileptor refinement + independent solver")
try:
    eset = {s: epi.Setup(s, S_LFP, 0.1, math.pi) for s in (2, 4, 8)}
    def epi_ref_chunk(regs):
        import numba; numba.set_num_threads(1)
        rows = []
        for reg in regs:
            par = epi.draw_parameters(wc.rng_stream(SEED, wc.S_PARAM, 22, 0, 0, reg))
            for hi in range(2):
                nb = epi.burn_samples(wc.rng_stream(SEED, epi.S_BURN, 22, 0, 0, reg, hi))
                zf = wc.rng_stream(SEED, wc.S_PRE, 22, 0, 0, reg, hi).standard_normal((nb * 8, 4))
                zfut = wc.rng_stream(SEED, wc.S_FUT, 22, 0, 0, reg, hi, 1).standard_normal((4, 10000 * 8, 4))
                for s, st in eset.items():
                    pre = epi.history_prefix(st, par, nb, agg(zf, 8 // s))
                    rec = {"regime": reg, "history": hi, "sub": s, "eligible": pre["eligible"]}
                    if pre["eligible"]:
                        res = epi.history_bank(st, par, pre, np.stack([agg(zfut[f], 8 // s) for f in range(4)]))
                        for f in range(4):
                            rows.append({**rec, "future": f, "y0": res[f, 0, 0], "y1": res[f, 1, 0], "dose": res[f, 1, 1]})
                    else:
                        rows.append({**rec, "future": -1, "y0": np.nan, "y1": np.nan, "dose": np.nan})
        return rows
    parts = Parallel(n_jobs=4)(delayed(epi_ref_chunk)(list(range(i, i + 20))) for i in range(0, 400, 20))
    D = pd.DataFrame([r for p in parts for r in p]); D.to_csv(f"{OUT}/epi_refinement_rows.csv", index=False)
    R["epi_refinement"] = refine_summary(D, (2, 4, 8), 8)
    print(json.dumps(R["epi_refinement"], indent=1, default=float), flush=True)
    # independent solver: plain NumPy Euler-Maruyama at 16 steps/sample driven by the same Brownian path,
    # with after-the-fact endpoint extraction and an independently coded controller.
    from scipy.signal import butter, lfilter
    def indep(par, nb, zfine, zfut_fine, treat, fine=16):
        dt = 0.1 / fine
        y = np.array(epi.Y_INIT, float)
        bb, aa = butter(4, 5.0, btype="highpass", fs=1000.0)
        zi = np.zeros(4)
        t = np.arange(-2000, 1) * 0.001
        kern = np.cos(2 * np.pi * 20 * t - math.pi) * np.exp(25.0 * t); kern = kern - math.fsum(kern) / len(kern)
        def f(y, I1):
            x1, y1, z, x2, y2, g = y
            f1 = (-x1 * x1 + 3 * x1) * x1 if x1 < 0 else (-x2 + 0.6 * (z - 4) ** 2) * x1
            return np.array([y1 - z + 3.1 + I1 + f1, 1 - 5 * x1 * x1 - y1,
                             par[1] * (4 * (x1 - par[0]) + (-0.1 * z ** 7 if z < 0 else 0.0) - z),
                             -y2 + x2 - x2 ** 3 + par[2] + 2 * g - 0.3 * (z - 3.5),
                             (-y2 + (0.0 if x2 < -0.25 else 6 * (x2 + 0.25))) / par[3], -0.01 * (g - 0.1 * x1)])
        sig = np.array([par[4], par[4], 0, par[5], par[5], 0]) * math.sqrt(dt)
        zz = np.vstack((zfine, zfut_fine))
        total = nb + 10000
        lfp = np.zeros(total); x1s = np.zeros(total + 1); x1s[0] = y[0]; dose = 0.0
        for i in range(total):
            o, zi = lfilter(bb, aa, [(y[3] - y[0]) / S_LFP], zi=zi); lfp[i] = o[0]
            stim = 0.0
            if treat and nb <= i < nb + 5000 and 6.0 - dose > 0:
                stim = min(3.0 * max(float(np.dot(kern, lfp[i - 2000:i + 1])) - 0.7, 0.0), 3.0)
                stim = min(stim, (6.0 - dose) / 0.001); dose += stim * 0.001
            for s in range(fine):
                zrow = zz[i * fine + s]
                y = y + dt * f(y, -0.1 * stim) + sig * np.array([zrow[0], zrow[1], 0, zrow[2], zrow[3], 0])
            x1s[i + 1] = y[0]
        quiet = x1s < epi.QTHR; run = 0; dur = 10.0
        for c in range(nb + 1, total + 1):
            run = run + 1 if quiet[c] else 0
            if run >= 251:
                dur = (c - nb) * 0.001; break
        return dur, dose, x1s[nb]
    rows = []
    e16 = epi.Setup(16, S_LFP, 0.1, math.pi)
    done = 0
    for reg in range(400, 460):
        if done >= 12: break
        par = epi.draw_parameters(wc.rng_stream(SEED, wc.S_PARAM, 22, 0, 0, reg))
        nb = 20000
        zf = wc.rng_stream(SEED, wc.S_PRE, 22, 0, 0, reg, 0).standard_normal((nb * 16, 4))
        zfut = wc.rng_stream(SEED, wc.S_FUT, 22, 0, 0, reg, 0, 1).standard_normal((1, 10000 * 16, 4))
        pre2 = epi.history_prefix(epi.Setup(2, S_LFP, 0.1, math.pi), par, nb, agg(zf, 8))
        pre16 = epi.history_prefix(e16, par, nb, zf)
        if not (pre2["eligible"] and pre16["eligible"]): continue
        r2 = epi.history_bank(epi.Setup(2, S_LFP, 0.1, math.pi), par, pre2, agg(zfut[0], 8)[None])[0]
        r16 = epi.history_bank(e16, par, pre16, zfut)[0]
        for arm in (0, 1):
            d, ds, x1d = indep(par, nb, zf, zfut[0], bool(arm))
            rows.append({"regime": reg, "arm": arm, "dur_heun_sub2": float(r2[arm, 0]), "dur_heun_sub16": float(r16[arm, 0]), "dur_indep_em16": d,
                         "dose_heun_sub2": float(r2[arm, 1]), "dose_heun_sub16": float(r16[arm, 1]), "dose_indep_em16": ds,
                         "x1_decision_heun16": pre16["E"], "x1_decision_em16": x1d})
        done += 1; print("independent solver history", done, f"t={time.time()-T0:.0f}s", flush=True)
    IV = pd.DataFrame(rows); IV.to_csv(f"{OUT}/epi_independent_solver_rows.csv", index=False)
    print(IV.round(3).to_string())
    R["epi_independent_solver"] = {"branches": len(IV),
        "median_abs_dur_diff_heun16_vs_em16": float((IV.dur_heun_sub16 - IV.dur_indep_em16).abs().median()),
        "max_abs_dur_diff_heun16_vs_em16": float((IV.dur_heun_sub16 - IV.dur_indep_em16).abs().max()),
        "median_abs_dur_diff_heun2_vs_em16": float((IV.dur_heun_sub2 - IV.dur_indep_em16).abs().median()),
        "max_abs_dur_diff_heun2_vs_em16": float((IV.dur_heun_sub2 - IV.dur_indep_em16).abs().max()),
        "frac_within_0.25_heun2_vs_em16": float(((IV.dur_heun_sub2 - IV.dur_indep_em16).abs() <= 0.25).mean())}
except Exception as exc:
    R["epi_numerics_error"] = {"error": repr(exc), "trace": traceback.format_exc()[-2500:]}
    print(R["epi_numerics_error"])
save()

# -- D. Epileptor opportunity
sect("D Epileptor opportunity structure")
hist, banks = popgen.generate(SEED, 23, 0, "ref", 1200, 4, [(wc.BANK_P, 16), (wc.BANK_C, 16)], shift=CFG, sub=2, n_jobs=4, want_ext=False)
el = hist["eligible"].to_numpy(); he = hist.loc[el].reset_index(drop=True)
P = popgen.bank_means(banks[wc.BANK_P][el]); C = popgen.bank_means(banks[wc.BANK_C][el])
yP = banks[wc.BANK_P][el][:, :, :, 0].astype(float)
tauP, tauC = P["y0"] - P["y1"], C["y0"] - C["y1"]
tie = wc.rng_stream(SEED, wc.S_TIES, 23, 0).random(len(he))
opp = {"regimes": 1200, "histories": int(len(hist)), "eligible": int(el.sum()), "eligible_fraction": float(el.mean()), "fail_any": float(np.nansum(P["fail"])),
       "never": float(P["y0"].mean()), "always": float(P["y1"].mean()), "ate": float(tauP.mean()), "dose_always": float(P["dose"].mean()),
       "censored_frac_untreated": float((yP[:, :, 0] >= 10).mean()), "censored_frac_treated": float((yP[:, :, 1] >= 10).mean()),
       "y0_quantiles": [float(v) for v in np.quantile(P["y0"], [0.05, 0.25, 0.5, 0.75, 0.95])],
       "pair_prolong_gt0.25": float(((yP[:, :, 1] - yP[:, :, 0]) > 0.25).mean()), "pair_shorten_gt0.25": float(((yP[:, :, 1] - yP[:, :, 0]) < -0.25).mean()),
       "var_true_tau": float(np.cov(tauP, tauC)[0, 1]), "var_true_mu0": float(np.cov(P["y0"], C["y0"])[0, 1]),
       "true_corr_mu0_tau": float(0.5 * (np.cov(P["y0"], tauC)[0, 1] + np.cov(C["y0"], tauP)[0, 1]) / math.sqrt(max(np.cov(tauP, tauC)[0, 1] * np.cov(P["y0"], C["y0"])[0, 1], 1e-12))),
       "frac_tauC_negative": float((tauC < 0).mean()), "harm_crossbank_mean(-tauP|tauC<0)": float((-tauP[tauC < 0]).mean()) if (tauC < 0).any() else None,
       "tau_quantiles_C": [float(v) for v in np.quantile(tauC, [0.05, 0.25, 0.5, 0.75, 0.95])],
       "recur0": float(P["recur0"].mean()), "recur1": float(P["recur1"].mean()), "log_rms_mean": float(he["log_rms"].mean())}
ER = pd.DataFrame(suite.eval_rankings({}, P, C, tie, {"pop": "ref"})); ER.to_csv(f"{OUT}/epi_reference_rankings.csv", index=False)
print(ER[ER.match != "best"].pivot_table(index="kind", columns=["match", "q"], values="dur").round(4))
R["epi_opportunity"] = opp; print(json.dumps(opp, indent=1, default=float)); save()
try:
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    half = he["regime"].to_numpy() < 600
    drv = {}
    for name, cols in {"params+state": ["p_a", "p_b", "p_c", "p_d", "p_taux", "p_tauy", "E", "I"], "F6": list(F6)}.items():
        X = he[cols].to_numpy(float); rec = {}; sc = {}
        for tgt, yC in (("tau", tauC), ("mu0", C["y0"])):
            sc[tgt] = HGB(learning_rate=0.05, max_depth=4, max_iter=400, min_samples_leaf=20, l2_regularization=1.0, random_state=1).fit(X[half], yC[half]).predict(X[~half])
        y0, y1, ds = P["y0"][~half], P["y1"][~half], P["dose"][~half]
        rd, _ = E.random_point(y0, y1, ds, 0.5)
        for tgt in ("tau", "mu0"):
            fr = E.frontier(E.order_desc(sc[tgt], tie[~half]), y0, y1, ds)
            rec[f"gain_count_q0.5_{tgt}"] = float(rd - E.at_count(fr, 0.5)[0]); rec[f"gain_dose_q0.5_{tgt}"] = float(rd - E.at_dose(fr, 0.5 * ds.mean())[0])
        drv[name] = rec
    R["epi_privileged_label_ceilings"] = drv; print(pd.DataFrame(drv).T.round(4).to_string())
except Exception as exc:
    R["epi_privileged_label_ceilings"] = {"error": repr(exc)}
save()

# - E. learner suite (dev cohorts)
sect("E Epileptor development cohorts")
data = {}
for c in range(4):
    tr_h, tr_b = popgen.generate(SEED, 24, c, "train", 1024, 4, [(wc.BANK_ASSIGNED, 1)], shift=CFG, sub=2, n_jobs=4, want_ext=False)
    ca_h, ca_b = popgen.generate(SEED, 24, c, "cal", 256, 4, [(wc.BANK_ASSIGNED, 1)], shift=CFG, sub=2, n_jobs=4, want_ext=False)
    te_h, te_b = popgen.generate(SEED, 24, c, "test", 256, 4, [(wc.BANK_P, 16), (wc.BANK_C, 16)], shift=CFG, sub=2, n_jobs=4, want_ext=False)
    data[c] = (suite.assigned_table(tr_h, tr_b[wc.BANK_ASSIGNED]), suite.assigned_table(ca_h, ca_b[wc.BANK_ASSIGNED]), te_h, te_b)
    print("generated cohort", c, f"t={time.time()-T0:.0f}s", flush=True)
def run(c, pack):
    import numba; numba.set_num_threads(1)
    tr_all, cal, te_h, te_b = pack
    el = te_h["eligible"].to_numpy(); te = te_h.loc[el].reset_index(drop=True)
    P = popgen.bank_means(te_b[wc.BANK_P][el]); C = popgen.bank_means(te_b[wc.BANK_C][el])
    tie = wc.rng_stream(SEED, wc.S_TIES, 24, c).random(len(te))
    return suite.cohort_eval(tr_all, cal, te, P, C, te_b[wc.BANK_P][el], tie, c, (64, 256, 1024), (("F6", F6),), ("ridge", "gbm"), gate_sizes=(256,), boot=50)
res = Parallel(n_jobs=4)(delayed(run)(c, data[c]) for c in range(4))
RK = pd.DataFrame([r for x in res for r in x["rank"]]); RK.to_csv(f"{OUT}/epi_dev_rankings.csv", index=False)
GT = pd.DataFrame([r for x in res for r in x["gate"]]); GT.to_csv(f"{OUT}/epi_dev_gates.csv", index=False)
rnd = RK[RK.kind == "random"].set_index(["cohort", "n_train", "cls", "match", "q"])["dur"]
K = RK[(RK.kind != "random") & (RK.match != "best")].copy()
K["gain"] = [rnd.loc[(r.cohort, r.n_train, r.cls, r.match, r.q)] - r.dur for r in K.itertuples()]
for match in ("count", "dose"):
    print(f"\nEpileptor gain vs random, {match}-matched q=0.5\n", K[(K.match == match) & (K.q == 0.5)].pivot_table(index=["cls", "kind"], columns="n_train", values="gain").round(4).to_string())
piv = K.pivot_table(index=["cohort", "n_train", "cls", "match", "q"], columns="kind", values="dur")
con = (piv["tben"] - piv["prog"]).rename("tben_minus_prog").reset_index()
print("\ntben - prog\n", con[con.q == 0.5].groupby(["match", "n_train", "cls"])["tben_minus_prog"].agg(["mean", "sem"]).round(4).to_string())
print("\nGates\n", GT.groupby(["cls", "gate"])[["coverage", "duration", "dose", "selected_mean_benefit", "harm", "missed_benefit", "ltt_certified"]].mean().round(4).to_string())
save()
print("D2 COMPLETE", f"t={time.time()-T0:.0f}s")
