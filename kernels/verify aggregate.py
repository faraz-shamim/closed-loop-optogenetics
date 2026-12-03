"""Verifier B - independent aggregation-level verification (no import of optoalloc).  Recomputes all five primary contrasts,
their 99% t intervals, Holm-adjusted p values and exact sign-flip p values from the raw per-cohort rank/gate rows
saved by C1/C3, recomputes gate net-harm counts and the C4 contrasts, and compares each with the A1 ledger."""
import glob, itertools, json, math, os
import numpy as np, pandas as pd
from scipy import stats
OUT = "/kaggle/working/verifier_b"; os.makedirs(OUT, exist_ok=True)
def cat(sub, name):
    fs = sorted(glob.glob(f"/kaggle/input/**/{sub}/{name}", recursive=True))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True), fs
L = json.load(open(glob.glob("/kaggle/input/**/a1/RESULTS_LEDGER.json", recursive=True)[0]))["values"]
rows = []
def chk(name, mine, key, tol=1e-9, rel=True):
    ref = L.get(key, {}).get("value")
    ok = ref is not None and abs(mine - ref) <= tol * (max(1.0, abs(ref)) if rel else 1.0)
    rows.append({"check": name, "independent": mine, "ledger_key": key, "ledger": ref, "tol": tol, "pass": bool(ok)})

def per_cohort(df, a, b, **sel):
    for k, v in sel.items():
        df = df[df[k] == v]
    A = df[df.kind == a].groupby("cohort")["dur"].mean(); B = df[df.kind == b].groupby("cohort")["dur"].mean()
    assert (df[df.kind == a].groupby("cohort").size() == 1).all(), "duplicate cells"
    return (A - B).dropna().sort_index().to_numpy()

def exact_signflip(x):
    x = np.asarray(x, float); obs = abs(x.mean()); n = len(x)
    if n > 22:
        return math.nan
    cnt = 0
    for s in itertools.product((1.0, -1.0), repeat=n):
        cnt += abs((x * np.array(s)).mean()) >= obs - 1e-15
    return cnt / 2 ** n

WR, f1 = cat("c1", "rank.csv.gz"); ER, f3 = cat("c3", "rank.csv.gz"); WG, _ = cat("c1", "gate.csv.gz")
WR, ER = WR[WR["pop"] == "test"], ER[ER["pop"] == "test"]
X = {"P1": per_cohort(WR, "tben", "prog", cls="gbm", n_train=256, match="count", q=0.5),
     "P2": per_cohort(WR, "tben", "prog", cls="gbm", n_train=256, match="dose", q=0.5),
     "P3": per_cohort(WR, "tben", "prog", cls="gbm", n_train=1024, match="count", q=0.5),
     "P4": per_cohort(ER, "tben", "prog", cls="gbm", n_train=256, match="count", q=0.5)}
g = WG[(WG["pop"] == "delay025") & (WG.cls == "gbm") & (WG.n_train == 256)]
X["P5"] = (g[g.gate == "ltt"].set_index("cohort")["duration"] - g[g.gate == "never"].set_index("cohort")["duration"]).sort_index().to_numpy()
level = 1 - 0.05 / 5; ps = {}
for k, x in X.items():
    n = len(x); m = x.mean(); se = x.std(ddof=1) / math.sqrt(n); t = stats.t.ppf(0.5 + level / 2, n - 1)
    p = 2 * stats.t.sf(abs(m / se), n - 1); ps[k] = p
    for f, v in (("mean", m), ("se", se), ("lo", m - t * se), ("hi", m + t * se), ("p_t", p), ("n", float(n))):
        chk(f"{k}.{f}", v, f"{k}.{f}", tol=1e-7)
    sf = exact_signflip(x)
    chk(f"{k}.p_signflip(exact vs ledger Monte Carlo/exact)", sf, f"{k}.p_signflip", tol=5e-3, rel=False)
# Holm step-down written independently
keys = sorted(ps, key=ps.get); run = 0.0
for i, k in enumerate(keys):
    run = max(run, min(1.0, (len(keys) - i) * ps[k])); chk(f"{k}.p_holm", run, f"{k}.p_holm", tol=1e-7)
# gate net-harm counts (selected mean benefit < 0 among cohorts with any selection)
for pop in ("test", "delay025", "delay010", "sgain125"):
    for gate in ("ltt", "point", "ltt_recal", "boot_q10"):
        e = WG[(WG["pop"] == pop) & (WG.cls == "gbm") & (WG.n_train == 256) & (WG.gate == gate)]
        if len(e):
            chk(f"gate {pop}/{gate} net-harm cohorts", float(((e.coverage > 0) & (e.selected_mean_benefit < 0)).sum()),
                f"wc.gate.{pop}.gbm.n256.{gate}.cohorts_selected_set_net_harmful")
            chk(f"gate {pop}/{gate} coverage mean", float(e.coverage.mean()), f"wc.gate.{pop}.gbm.n256.{gate}.coverage_mean")
# C4 contrasts from C4 raw rank rows
C4, _ = cat("c4", "rank.csv.gz")
for match in ("count", "dose"):
    for a, b in (("tben", "prog"), ("tben", "random"), ("prog", "random"), ("oracle_tau", "random")):
        x = per_cohort(C4, a, b, match=match, q=0.5)
        chk(f"C4 {a}-{b} {match} mean", float(x.mean()), f"wc.refined.{a}_minus_{b}.{match}.mean")
# Epileptor adequacy gate decision re-derived from its saved per-regime rows
for sub in ("c3", "c3b"):
    fs = glob.glob(f"/kaggle/input/**/{sub}/EPI_ADEQUACY_GATE.json", recursive=True)
    if fs:
        d = json.load(open(fs[0])); dec = all(abs(d[k]["mean"]) < 0.05 for k in ("d_y0", "d_y1", "d_tau")) and d["eligibility_agreement"] >= 0.95
        rows.append({"check": f"{sub} adequacy decision re-derived", "independent": float(dec), "ledger_key": "", "ledger": float(d["passed"]), "tol": 0, "pass": dec == d["passed"]})
C = pd.DataFrame(rows); C.to_csv(f"{OUT}/verification_checks_aggregate.csv", index=False)
print(C.to_string()); print("ALL PASS" if C["pass"].all() else "FAILURES PRESENT")
json.dump({"kernel": KERNEL_SLUG, "main_sha256": MAIN_SHA256, "checks": len(C), "failures": int((~C["pass"]).sum()),
           "inputs": f1 + f3}, open(f"{OUT}/VERIFIER_B_RESULT.json", "w"), indent=1)
