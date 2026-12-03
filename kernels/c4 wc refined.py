"""C4 - CONFIRMATORY sensitivity: the Wilson-Cowan task integrated at h = 0.25 ms (sub-step 4; endpoint and
controller still on the published 1 ms grid).  8 fresh cohorts (seed stage 101), GBM/F6 learners, n = 256.
Purpose: test whether the primary benefit-vs-prognosis conclusions survive the step refinement that D1/D2 showed
changes absolute durations by ~1 model second.
"""
import json, math, os, sys, time, hashlib
import numpy as np, pandas as pd
OUT = "/kaggle/working/c4"; os.makedirs(OUT, exist_ok=True)
from optoalloc import wc, popgen, suite, evalpol as E
from optoalloc import PROTOCOL_ID
from optoalloc.features import F6
SEED, STAGE, SUB = 261116, 101, 4
COHORTS = list(range(8))
T0 = time.time()
R = {"kernel": KERNEL_SLUG, "package_sha256": PACKAGE_SHA256, "main_sha256": MAIN_SHA256, "stage": "confirmatory",
     "protocol": PROTOCOL_ID, "sub": SUB, "cohorts": COHORTS, "seed_stage": STAGE}
from joblib import Parallel, delayed
def gen(c):
    tr_h, tr_b = popgen.generate(SEED, STAGE, c, "train", 256, 4, [(wc.BANK_ASSIGNED, 1)], sub=SUB, n_jobs=4, want_ext=False)
    te_h, te_b = popgen.generate(SEED, STAGE, c, "test", 256, 4, [(wc.BANK_P, 16), (wc.BANK_C, 16)], sub=SUB, n_jobs=4, want_ext=False)
    return suite.assigned_table(tr_h, tr_b[wc.BANK_ASSIGNED]), te_h, te_b
def run(c, pk):
    import numba; numba.set_num_threads(1)
    tr, te_h, te_b = pk
    el = te_h["eligible"].to_numpy(); te = te_h.loc[el].reset_index(drop=True)
    P = popgen.bank_means(te_b[wc.BANK_P][el]); C = popgen.bank_means(te_b[wc.BANK_C][el])
    tie = wc.rng_stream(SEED, wc.S_TIES, STAGE, c).random(len(te))
    return suite.cohort_eval(tr, None, te, P, C, te_b[wc.BANK_P][el], tie, c, (256,), (("F6", F6),), ("gbm",), gate_sizes=())
rank = []
for i in range(0, 8, 4):
    packs = {c: gen(c) for c in COHORTS[i:i + 4]}
    print("generated", list(packs), f"t={time.time()-T0:.0f}s", flush=True)
    for r in Parallel(n_jobs=4)(delayed(run)(c, packs[c]) for c in packs):
        rank += r["rank"]
    pd.DataFrame(rank).to_csv(f"{OUT}/rank.csv.gz", index=False)
K = pd.DataFrame(rank)
piv = K[K.match.isin(["count", "dose"]) & (K.q == 0.5)].pivot_table(index=["cohort", "match"], columns="kind", values="dur")
rows = []
for m in ("count", "dose"):
    p = piv.xs(m, level="match")
    for name, (a, b) in {"tben_minus_prog": ("tben", "prog"), "tben_minus_random": ("tben", "random"),
                         "prog_minus_random": ("prog", "random"), "oracle_tau_minus_random": ("oracle_tau", "random")}.items():
        rows.append({"name": f"{name}.{m}", **E.t_interval((p[a] - p[b]).to_numpy())})
b = K[(K.kind == "random") & (K.match == "count") & (K.q == 0.5)]
rows.append({"name": "ate_never_minus_always", **E.t_interval((b.never - b.always).to_numpy())})
rows.append({"name": "never_mean", **E.t_interval(b.never.to_numpy())})
pd.DataFrame(rows).to_csv(f"{OUT}/c4_contrasts.csv", index=False)
print(pd.DataFrame(rows).to_string())
R["outputs"] = {f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(OUT))}
R["status"] = "completed"; R["elapsed_s"] = time.time() - T0
json.dump(R, open(f"{OUT}/C4_RESULT.json", "w"), indent=1, default=float)
print("C4 COMPLETE")
