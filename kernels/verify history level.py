"""Verifier A - independent history-level verification (no import of optoalloc.suite / optoalloc.evalpol).
Recomputes P1/P2/P3 from history-level evidence saved by C1 (test_history_level.csv.gz: GBM mu0/mu1 predictions,
bank-P/C history means, tie keys) with separately written ranking, dose-matching and t-interval code, and compares
with the A1 ledger.  Also re-derives population descriptors and checks units/sign conventions.
"""
import glob, json, math, os
import numpy as np, pandas as pd
from scipy import stats
OUT = "/kaggle/working/verifier_a"; os.makedirs(OUT, exist_ok=True)
H = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("/kaggle/input/**/c1/test_history_level.csv.gz", recursive=True))], ignore_index=True)
L = json.load(open(glob.glob("/kaggle/input/**/a1/RESULTS_LEDGER.json", recursive=True)[0]))["values"]
checks = []
def chk(name, mine, ledger_key, tol=1e-9):
    ref = L.get(ledger_key, {}).get("value")
    ok = ref is not None and abs(mine - ref) <= tol * max(1, abs(ref))
    checks.append({"check": name, "independent": mine, "ledger_key": ledger_key, "ledger": ref, "pass": bool(ok)})

def treat_order(score, tie):
    # sort by score descending; ties by tie key ascending
    idx = list(range(len(score)))
    idx.sort(key=lambda i: (-score[i], tie[i]))
    return np.array(idx)

def policy_value_count(order, y0, y1, q):
    k = int(math.floor(q * len(y0)))
    treated = np.zeros(len(y0), bool); treated[order[:k]] = True
    return float(np.mean(np.where(treated, y1, y0)))

def policy_value_dose(order, y0, y1, dose, q):
    budget = q * float(np.sum(dose))           # total delivered input allowed = q x always-on total
    used, val = 0.0, y0.astype(float).copy()
    for i in order:
        if used + dose[i] <= budget:
            used += dose[i]; val[i] = y1[i]
        else:
            frac = (budget - used) / dose[i] if dose[i] > 0 else 0.0
            val[i] = y0[i] + frac * (y1[i] - y0[i]); break
    return float(np.mean(val))

def tci(x, level):
    x = np.asarray(x, float); n = len(x); m = x.mean(); se = x.std(ddof=1) / math.sqrt(n)
    t = stats.t.ppf(0.5 + level / 2, n - 1)
    return m, se, m - t * se, m + t * se, 2 * stats.t.sf(abs(m / se), n - 1)

res = {}
for n, tag in ((256, "P1"), (1024, "P3")):
    dc, dd = [], []
    for c, g in H.groupby("cohort"):
        y0, y1, dose, tie = g.P_y0.to_numpy(), g.P_y1.to_numpy(), g.P_dose.to_numpy(), g.tie.to_numpy()
        mu0, mu1 = g[f"gbm{n}_mu0"].to_numpy(), g[f"gbm{n}_mu1"].to_numpy()
        ob, op = treat_order(mu0 - mu1, tie), treat_order(mu0, tie)
        dc.append(policy_value_count(ob, y0, y1, 0.5) - policy_value_count(op, y0, y1, 0.5))
        dd.append(policy_value_dose(ob, y0, y1, dose, 0.5) - policy_value_dose(op, y0, y1, dose, 0.5))
    res[tag] = dc
    if n == 256:
        res["P2"] = dd
for tag in ("P1", "P2", "P3"):
    m, se, lo, hi, p = tci(res[tag], 0.99)
    for k, v in (("mean", m), ("se", se), ("lo", lo), ("hi", hi), ("p_t", p)):
        chk(f"{tag}.{k}", v, f"{tag}.{k}", tol=1e-7)
    chk(f"{tag}.n", float(len(res[tag])), f"{tag}.n")
# sign/unit sanity: never - always among eligible test histories equals mean bank-P benefit
ate = H.groupby("cohort").apply(lambda g: (g.P_y0 - g.P_y1).mean())
checks.append({"check": "ate_positive_units_model_seconds", "independent": float(ate.mean()), "pass": bool(0 < ate.mean() < 10)})
checks.append({"check": "durations_within_[0,10]", "independent": float(H[["P_y0", "P_y1"]].to_numpy().max()),
               "pass": bool((H[["P_y0", "P_y1"]].to_numpy() >= 0).all() and (H[["P_y0", "P_y1"]].to_numpy() <= 10).all())})
checks.append({"check": "one_row_per_history", "independent": int(H.duplicated(["cohort", "regime", "history"]).sum()),
               "pass": bool(not H.duplicated(["cohort", "regime", "history"]).any())})
C = pd.DataFrame(checks); C.to_csv(f"{OUT}/verification_checks.csv", index=False)
print(C.to_string()); print("ALL PASS" if C["pass"].all() else "FAILURES PRESENT")
json.dump({"kernel": KERNEL_SLUG, "checks": len(C), "failures": int((~C["pass"]).sum())}, open(f"{OUT}/VERIFIER_A_RESULT.json", "w"), indent=1)
