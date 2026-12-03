"""A1 - frozen confirmatory analysis (pre-registered protocol).
Reads only the saved outputs of the completed confirmatory kernels mounted under /kaggle/input.
Produces every source table and the machine-readable results ledger used by the manuscript.
"""
import glob, hashlib, json, math, os, sys, time
import numpy as np, pandas as pd
from scipy import stats
OUT = "/kaggle/working/a1"; os.makedirs(OUT, exist_ok=True)
from optoalloc import evalpol as E
from optoalloc import PROTOCOL_ID
MARGIN = 0.25           # prespecified descriptive engineering scale (model seconds / second-equivalents)
ALPHA, FAMILY = 0.05, 5
LEDGER = {}
def put(key, value, source):
    LEDGER[key] = {"value": value, "source": source}

def load(pattern):
    files = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return files

def read_all(sub, name):
    files = load(f"{sub}/{name}")
    if not files:
        return pd.DataFrame(), []
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True), files

SRC = {}
def get(model, name):
    df, files = read_all({"wc": "c1", "epi": "c3", "epib": "c3b"}[model], name)
    SRC[(model, name)] = files
    return df

receipts = {}
for f in load("C1_RECEIPT.json") + load("C3_RECEIPT.json") + load("C4_RESULT.json"):
    r = json.load(open(f)); receipts[r["kernel"]] = {k: r.get(k) for k in ("kernel", "package_sha256", "main_sha256", "status", "cohorts", "seed_stage", "elapsed_s", "outputs", "env", "gate_result")}
json.dump(receipts, open(f"{OUT}/input_receipts.json", "w"), indent=1, default=str)
print("input kernels:", list(receipts))
assert all(r["status"] == "completed" for r in receipts.values()), "an input kernel did not complete"

def summarize(x, level=0.95):
    ci = E.t_interval(x, level)
    return {**ci, "p_signflip": E.signflip_p(x) if ci["n"] > 1 else math.nan}

def contrast_series(rank, kind_a, kind_b, **sel):
    d = rank
    for k, v in sel.items():
        d = d[d[k] == v]
    p = d.pivot_table(index="cohort", columns="kind", values="dur")
    return (p[kind_a] - p[kind_b]).dropna()

rows_primary, all_tables = [], {}
RANK = {m: get(m, "rank.csv.gz") for m in ("wc", "epi", "epib")}
GATE = {m: get(m, "gate.csv.gz") for m in ("wc", "epi", "epib")}
CALS = {m: get(m, "cal.csv.gz") for m in ("wc", "epi", "epib")}
FRONT = {m: get(m, "front.csv.gz") for m in ("wc", "epi", "epib")}
COUNTS = {m: get(m, "cohort_counts.csv") for m in ("wc", "epi", "epib")}
for m in ("wc", "epi", "epib"):
    print(m, "rank rows", len(RANK[m]), "cohorts", RANK[m]["cohort"].nunique() if len(RANK[m]) else 0)

# - primary family
prim = {}
wc_ = RANK["wc"]; wt = wc_[wc_["pop"] == "test"]
prim["P1"] = ("WC: T-benefit minus prognosis, GBM, n=256, count-matched q=0.5",
              contrast_series(wt, "tben", "prog", cls="gbm", n_train=256, match="count", q=0.5))
prim["P2"] = ("WC: T-benefit minus prognosis, GBM, n=256, dose-matched at 50% of always-on input",
              contrast_series(wt, "tben", "prog", cls="gbm", n_train=256, match="dose", q=0.5))
prim["P3"] = ("WC: T-benefit minus prognosis, GBM, n=1024, count-matched q=0.5",
              contrast_series(wt, "tben", "prog", cls="gbm", n_train=1024, match="count", q=0.5))
if len(RANK["epi"]):
    et = RANK["epi"][RANK["epi"]["pop"] == "test"]
    prim["P4"] = ("Epileptor: T-benefit minus prognosis, GBM, n=256, count-matched q=0.5",
                  contrast_series(et, "tben", "prog", cls="gbm", n_train=256, match="count", q=0.5))
g = GATE["wc"]
gd = g[(g["pop"] == "delay025") & (g["cls"] == "gbm") & (g["n_train"] == 256)].pivot_table(index="cohort", columns="gate", values="duration")
if len(gd):
    prim["P5"] = ("WC, 25 ms feedback delay: certified (LTT) gate minus never-enable duration, GBM, n=256", (gd["ltt"] - gd["never"]).dropna())
pvals, keys = [], []
for k, (label, x) in prim.items():
    s = summarize(x, 1 - ALPHA / FAMILY)
    rows_primary.append({"id": k, "contrast": label, **s})
    pvals.append(s["p_t"]); keys.append(k)
adj = E.holm(pvals)
for r, a in zip(rows_primary, adj):
    r["p_holm"] = float(a)
    r["reject_at_0.05_holm"] = bool(a < ALPHA)
    r["ci_inside_pm_margin"] = bool(r["lo"] > -MARGIN and r["hi"] < MARGIN)
    r["ci_excludes_margin_favouring_first"] = bool(r["hi"] < -MARGIN)
    r["interval_level"] = 1 - ALPHA / FAMILY
T1 = pd.DataFrame(rows_primary); T1.to_csv(f"{OUT}/T1_primary_family.csv", index=False)
print(T1.to_string())
for r in rows_primary:
    for f in ("mean", "se", "lo", "hi", "p_t", "p_holm", "p_signflip", "n"):
        put(f"{r['id']}.{f}", r[f], "T1_primary_family.csv")
if prim.get("P4") is None:
    put("P4.status", "not_evaluated_gate_failed_or_missing", "T1_primary_family.csv")

# - gains, learning curves, contrasts
def gains(rank):
    d = rank[rank["match"].isin(["count", "dose"])]
    key = ["cohort", "n_train", "cls", "pop", "match", "q"]
    rnd = d[d.kind == "random"].set_index(key)["dur"]
    k = d[d.kind != "random"].copy()
    k["gain"] = rnd.reindex(pd.MultiIndex.from_frame(k[key])).to_numpy() - k["dur"].to_numpy()
    return k

for m in ("wc", "epi", "epib"):
    if not len(RANK[m]):
        continue
    K = gains(RANK[m])
    rows = []
    for keys_, grp in K.groupby(["pop", "match", "q", "n_train", "cls", "kind"]):
        rows.append({**dict(zip(["pop", "match", "q", "n_train", "cls", "kind"], keys_)), **E.t_interval(grp["gain"].to_numpy())})
    T2 = pd.DataFrame(rows); T2.to_csv(f"{OUT}/T2_{m}_gain_vs_random.csv", index=False)
    for r in T2[(T2["pop"] == "test") & (T2.q == 0.5)].itertuples():
        for f in ("mean", "se", "lo", "hi", "n"):
            put(f"{m}.gain.{r.match}.{r.cls}.n{r.n_train}.{r.kind}.{f}", getattr(r, f), f"T2_{m}_gain_vs_random.csv")
    piv = RANK[m][RANK[m]["match"].isin(["count", "dose"])].pivot_table(index=["cohort", "pop", "n_train", "cls", "match", "q"], columns="kind", values="dur")
    defs = {"tben_minus_prog": ("tben", "prog"), "sben_minus_prog": ("sben", "prog"), "dr_minus_prog": ("dr", "prog"),
            "tben_minus_prog2x": ("tben", "prog2x"), "tprog1_minus_tben": ("tprog1", "tben"), "tprog1_minus_prog": ("tprog1", "prog"),
            "perm_minus_random": ("perm", "random"), "prog_minus_random": ("prog", "random"), "tben_minus_random": ("tben", "random"),
            "tben_per_dose_minus_tben": ("tben_per_dose", "tben"), "refspec_sben_minus_rfprog": ("sben", "prog_rf_ref"),
            "oracle_tau_minus_random": ("oracle_tau", "random"), "oracle_prog_minus_random": ("oracle_prog", "random"),
            "oracle_invprog_minus_random": ("oracle_invprog", "random"), "tben_minus_oracle_tau": ("tben", "oracle_tau")}
    rows = []
    for name, (a, b) in defs.items():
        if a not in piv or b not in piv:
            continue
        d = (piv[a] - piv[b]).dropna().reset_index(name="v")
        for keys_, grp in d.groupby(["pop", "n_train", "cls", "match", "q"]):
            s = summarize(grp["v"].to_numpy())
            rows.append({"contrast": name, **dict(zip(["pop", "n_train", "cls", "match", "q"], keys_)), **s,
                         "ci_inside_pm_margin": bool(s["lo"] > -MARGIN and s["hi"] < MARGIN)})
    T3 = pd.DataFrame(rows); T3.to_csv(f"{OUT}/T3_{m}_contrasts.csv", index=False)
    for r in T3[(T3.q == 0.5)].itertuples():
        for f in ("mean", "se", "lo", "hi", "p_t", "n"):
            put(f"{m}.{r.pop}.{r.contrast}.{r.match}.{r.cls}.n{r.n_train}.{f}", getattr(r, f), f"T3_{m}_contrasts.csv")
    # population descriptors
    b = RANK[m][(RANK[m].kind == "random") & (RANK[m].match == "count") & (RANK[m].q == 0.5) & (RANK[m].n_train == 256) & (RANK[m].cls == "gbm")]
    rows = []
    for pop, grp in b.groupby("pop"):
        rec = {"pop": pop, "cohorts": len(grp)}
        for col in ("never", "always", "dose_always", "n_eligible"):
            ci = E.t_interval(grp[col].to_numpy()); rec.update({f"{col}_mean": ci["mean"], f"{col}_se": ci["se"]})
        ate = E.t_interval((grp["never"] - grp["always"]).to_numpy()); rec.update({"ate_mean": ate["mean"], "ate_se": ate["se"], "ate_lo": ate["lo"], "ate_hi": ate["hi"]})
        rows.append(rec)
    T4 = pd.DataFrame(rows); T4.to_csv(f"{OUT}/T4_{m}_population.csv", index=False)
    for r in T4.itertuples():
        for f in T4.columns[1:]:
            put(f"{m}.{r.pop}.population.{f}", getattr(r, f), f"T4_{m}_population.csv")
    # best achievable point on each frontier (how far does unconstrained ranking go?)
    bst = RANK[m][RANK[m].match == "best"]
    T4b = bst.groupby(["pop", "n_train", "cls", "kind"]).agg(dur=("dur", "mean"), cov=("cov", "mean"), always=("always", "mean"), never=("never", "mean")).reset_index()
    T4b.to_csv(f"{OUT}/T4b_{m}_best_frontier_point.csv", index=False)
    # frontier means for figures
    if len(FRONT[m]):
        fm = FRONT[m].groupby(["n_train", "cls", "kind", "u"])[["dur_by_count", "dur_by_dose", "dose_by_count"]].agg(["mean", "sem"]).reset_index()
        fm.columns = ["_".join([c for c in col if c]) for col in fm.columns]
        fm.to_csv(f"{OUT}/T9_{m}_frontier_mean.csv", index=False)
        # area between prognosis and benefit frontiers over the whole dose axis (per cohort)
        fr = FRONT[m][(FRONT[m].cls == "gbm")].pivot_table(index=["cohort", "n_train", "u"], columns="kind", values="dur_by_dose")
        ar = (fr["tben"] - fr["prog"]).groupby(level=["cohort", "n_train"]).mean().reset_index(name="v")
        for n, grp in ar.groupby("n_train"):
            s = summarize(grp["v"].to_numpy())
            for f in ("mean", "se", "lo", "hi", "p_t", "n"):
                put(f"{m}.frontier_mean_gap_dose_axis.gbm.n{n}.{f}", s[f], f"T9_{m}_frontier_mean.csv (per-cohort front.csv.gz)")
    # calibration of benefit predictions
    if len(CALS[m]):
        cs = CALS[m].groupby(["pop", "n_train", "cls"])[["cal_slope", "cal_intercept", "cal_ece", "mean_pred", "mean_true", "rmse_to_bankmean"]].agg(["mean", "sem"]).reset_index()
        cs.columns = ["_".join([c for c in col if c]) for col in cs.columns]
        cs.to_csv(f"{OUT}/T8_{m}_calibration.csv", index=False)
        for r in cs[cs["pop"] == "test"].itertuples():
            for f in ("cal_slope_mean", "cal_slope_sem", "cal_ece_mean", "cal_intercept_mean"):
                put(f"{m}.calibration.{r.cls}.n{r.n_train}.{f}", getattr(r, f), f"T8_{m}_calibration.csv")
    COUNTS[m].to_csv(f"{OUT}/T10_{m}_cohort_counts.csv", index=False)
    if len(COUNTS[m]):
        for col in ("train_elig", "cal_elig", "test_elig", "fail_train", "fail_test", "prefix_fail"):
            put(f"{m}.counts.{col}.sum", float(COUNTS[m][col].sum()), f"T10_{m}_cohort_counts.csv")
        put(f"{m}.counts.cohorts", int(len(COUNTS[m])), f"T10_{m}_cohort_counts.csv")

# - gates
for m in ("wc", "epi", "epib"):
    G = GATE[m]
    if not len(G):
        continue
    metrics = ["coverage", "duration", "dose", "selected_mean_benefit", "harm", "missed_benefit", "selected_harmful_fraction",
               "pair_prolong_frac", "burden", "active_time", "recurrence"]
    rows = []
    for keys_, grp in G.groupby(["pop", "n_train", "cls", "gate"]):
        rec = dict(zip(["pop", "n_train", "cls", "gate"], keys_)); rec["cohorts"] = len(grp)
        for mt in metrics:
            if mt in grp:
                ci = E.t_interval(grp[mt].to_numpy()); rec.update({f"{mt}_mean": ci["mean"], f"{mt}_se": ci["se"]})
        nonempty = grp[grp["coverage"] > 0]
        rec["cohorts_with_selection"] = len(nonempty)
        viol = int((nonempty["selected_mean_benefit"] < 0).sum())
        rec["cohorts_selected_set_net_harmful"] = viol
        # denominator: all cohorts (an empty selection cannot violate)
        rec["violation_rate"] = viol / len(grp)
        lo, hi = stats.beta.ppf([0.025, 0.975], [viol, viol + 1], [len(grp) - viol + 1, len(grp) - viol]) if len(grp) else (math.nan, math.nan)
        rec["violation_lo"] = 0.0 if viol == 0 else float(lo); rec["violation_hi"] = 1.0 if viol == len(grp) else float(hi)
        rec["violation_p_exceeds_delta0.10"] = float(stats.binom.sf(viol - 1, len(grp), 0.10))
        rec["ltt_certified_mean"] = float(grp["ltt_certified"].mean())
        if "recal_certified" in grp:
            rec["recal_certified_mean"] = float(grp["recal_certified"].mean())
        rec["ood_reject_frac_mean"] = float(grp["ood_reject_frac"].mean())
        rows.append(rec)
    T5 = pd.DataFrame(rows); T5.to_csv(f"{OUT}/T5_{m}_gates.csv", index=False)
    for r in T5.to_dict("records"):   # dict records: column names containing '.' are not valid itertuples attributes
        for f in [c for c in T5.columns if c not in ("pop", "n_train", "cls", "gate")]:
            put(f"{m}.gate.{r['pop']}.{r['cls']}.n{r['n_train']}.{r['gate']}.{f}", r[f], f"T5_{m}_gates.csv")
    piv = G.pivot_table(index=["cohort", "pop", "n_train", "cls"], columns="gate", values="duration")
    rows = []
    for gname in [c for c in piv.columns if c not in ("never",)]:
        for ref in ("never", "always", "point"):
            if gname == ref or ref not in piv:
                continue
            d = (piv[gname] - piv[ref]).dropna().reset_index(name="v")
            for keys_, grp in d.groupby(["pop", "n_train", "cls"]):
                s = summarize(grp["v"].to_numpy())
                rows.append({"gate": gname, "minus": ref, **dict(zip(["pop", "n_train", "cls"], keys_)), **s})
    T6 = pd.DataFrame(rows); T6.to_csv(f"{OUT}/T6_{m}_gate_duration_contrasts.csv", index=False)
    for r in T6.itertuples():
        for f in ("mean", "se", "lo", "hi", "p_t", "n"):
            put(f"{m}.gatecontrast.{r.pop}.{r.cls}.n{r.n_train}.{r.gate}_minus_{r.minus}.{f}", getattr(r, f), f"T6_{m}_gate_duration_contrasts.csv")

# -- Epileptor zero-shot transfer + gate record
for f in load("c3/zero_shot.csv.gz") + load("c3b/zero_shot.csv.gz"):
    Z = pd.read_csv(f); tag = "epib" if "/c3b/" in f else "epi"
    rnd = Z[Z.kind == "random"].set_index(["cohort", "n_train", "cls", "match", "q"])["dur"]
    k = Z[(Z.kind != "random") & Z["match"].isin(["count", "dose"])].copy()
    k["gain"] = rnd.reindex(pd.MultiIndex.from_frame(k[["cohort", "n_train", "cls", "match", "q"]])).to_numpy() - k["dur"].to_numpy()
    rows = [{**dict(zip(["match", "q", "n_train", "cls", "kind"], keys_)), **summarize(grp["gain"].to_numpy())} for keys_, grp in k.groupby(["match", "q", "n_train", "cls", "kind"])]
    T11 = pd.DataFrame(rows); T11.to_csv(f"{OUT}/T11_{tag}_zero_shot_transfer.csv", index=False)
    for r in T11[T11.q == 0.5].itertuples():
        for ff in ("mean", "se", "lo", "hi", "p_t", "n"):
            put(f"{tag}.zero_shot.gain.{r.match}.{r.cls}.n{r.n_train}.{r.kind}.{ff}", getattr(r, ff), f"T11_{tag}_zero_shot_transfer.csv")
for f in load("c3/EPI_ADEQUACY_GATE.json") + load("c3b/EPI_ADEQUACY_GATE.json") + load("c4/C4_RESULT.json"):
    d = json.load(open(f)); json.dump(d, open(f"{OUT}/{f.split('/')[-2]}_{os.path.basename(f)}", "w"), indent=1, default=str)
for f in load("c4/c4_contrasts.csv"):
    C4 = pd.read_csv(f); C4.to_csv(f"{OUT}/T12_wc_refined_step_sensitivity.csv", index=False)
    for r in C4.itertuples():
        for ff in ("mean", "se", "lo", "hi", "p_t", "n"):
            put(f"wc.refined.{r.name}.{ff}", getattr(r, ff), "T12_wc_refined_step_sensitivity.csv")

json.dump({"protocol": PROTOCOL_ID, "kernel": KERNEL_SLUG, "package_sha256": PACKAGE_SHA256, "main_sha256": MAIN_SHA256,
           "inputs": receipts, "values": LEDGER}, open(f"{OUT}/RESULTS_LEDGER.json", "w"), indent=1, default=float)
man = {f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(OUT))}
json.dump(man, open(f"{OUT}/A1_MANIFEST.json", "w"), indent=1)
print("ledger entries:", len(LEDGER)); print("A1 COMPLETE")
