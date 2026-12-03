"""C1 - CONFIRMATORY Wilson-Cowan experiment (pre-registered protocol, seed stage 100).
Fresh cohorts in the fixed seed namespace; nothing generated here was seen during development.
Cohort range and whether deployment-shift populations are evaluated are fixed by the kernel slug:
  ...-{a,b,c,d,e}-a01 : cohorts 0-3, 4-7, 8-11, 12-15, 16-19; all with the nine frozen shift conditions
Per cohort: 1024 training regimes (nested 64/256/1024), 256 calibration regimes, 256 test regimes,
4 histories per regime; one randomized assigned outcome per training/calibration history;
test histories: evaluation bank P (32 paired futures) + independent reference bank C (32).
"""
import json, math, os, sys, time
import numpy as np, pandas as pd
OUT = "/kaggle/working/c1"; os.makedirs(OUT, exist_ok=True)
from optoalloc import wc, popgen, suite, evalpol as E
from optoalloc import PROTOCOL_ID
from optoalloc.features import F6
SEED, STAGE = 261116, 100
PART = KERNEL_SLUG.split("-")[-2]          # a..e -> cohorts 4k..4k+3 (20 confirmatory cohorts)
COHORTS = list(range(4 * "abcde".index(PART), 4 * "abcde".index(PART) + 4))
WITH_SHIFT = True
SHIFTS = {"noise005": {"noise_sd": 0.05}, "delay010": {"delay_steps": 10}, "delay025": {"delay_steps": 25},
          "missing010": {"missing_p": 0.10}, "sgain075": {"sensor_gain": 0.75}, "sgain125": {"sensor_gain": 1.25},
          "again075": {"actuator_gain": 0.75}, "dP+02": {"param": {"dP": 0.2}}, "tau110": {"param": {"tau_scale": 1.1}}}
SIZES, CLASSES = (64, 256, 1024), ("ridge", "gbm")
N_TRAIN, N_CAL, N_TEST, HPR, FP, FC = 1024, 256, 256, 4, 32, 32
N_TEST_SHIFT, F_SHIFT = 128, 16
T0 = time.time()
R = {"kernel": KERNEL_SLUG, "package_sha256": PACKAGE_SHA256, "main_sha256": MAIN_SHA256, "stage": "confirmatory",
     "protocol": PROTOCOL_ID, "seed": SEED, "seed_stage": STAGE, "cohorts": COHORTS, "with_shift": WITH_SHIFT,
     "design": {"train": N_TRAIN, "cal": N_CAL, "test": N_TEST, "histories_per_regime": HPR, "P": FP, "C": FC,
                "shift_test_regimes": N_TEST_SHIFT, "shift_futures": F_SHIFT, "shifts": SHIFTS}}
import numba, scipy, sklearn
R["env"] = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
            "sklearn": sklearn.__version__, "pandas": pd.__version__, "docker_image": os.environ.get("KAGGLE_DOCKER_IMAGE", "unknown")}

def gen_cohort(c):
    tr_h, tr_b = popgen.generate(SEED, STAGE, c, "train", N_TRAIN, HPR, [(wc.BANK_ASSIGNED, 1)], n_jobs=4, want_ext=False)
    ca_h, ca_b = popgen.generate(SEED, STAGE, c, "cal", N_CAL, HPR, [(wc.BANK_ASSIGNED, 1)], n_jobs=4, want_ext=False)
    te_h, te_b = popgen.generate(SEED, STAGE, c, "test", N_TEST, HPR, [(wc.BANK_P, FP), (wc.BANK_C, FC)], n_jobs=4, want_ext=False)
    pack = {"tr": suite.assigned_table(tr_h, tr_b[wc.BANK_ASSIGNED]), "cal": suite.assigned_table(ca_h, ca_b[wc.BANK_ASSIGNED]),
            "te_h": te_h, "te_b": te_b, "shift": {},
            "counts": {"cohort": c, "train_hist": len(tr_h), "train_elig": int(tr_h.eligible.sum()), "cal_elig": int(ca_h.eligible.sum()),
                       "test_hist": len(te_h), "test_elig": int(te_h.eligible.sum()),
                       "fail_train": float(np.nansum(tr_b[wc.BANK_ASSIGNED][:, :, :, 5])), "fail_test": float(np.nansum(te_b[wc.BANK_P][:, :, :, 5]) + np.nansum(te_b[wc.BANK_C][:, :, :, 5])),
                       "prefix_fail": int((tr_h.prefix_fail >= 0).sum() + (te_h.prefix_fail >= 0).sum() + (ca_h.prefix_fail >= 0).sum())}}
    if WITH_SHIFT:
        for name, kw in SHIFTS.items():
            sh = wc.shift_cfg(**kw)
            sh_h, sh_b = popgen.generate(SEED, STAGE, c, "test", N_TEST_SHIFT, HPR, [(wc.BANK_P, F_SHIFT), (wc.BANK_C, F_SHIFT)], shift=sh, n_jobs=4, want_ext=False)
            rc_h, rc_b = popgen.generate(SEED, STAGE, c, "cal", N_CAL, HPR, [(wc.BANK_ASSIGNED, 1)], shift=sh, n_jobs=4, want_ext=False)
            pack["shift"][name] = (sh_h, sh_b, suite.assigned_table(rc_h, rc_b[wc.BANK_ASSIGNED]))
    return pack

def run_cohort(c, pack):
    import numba; numba.set_num_threads(1)
    te_h, te_b = pack["te_h"], pack["te_b"]
    el = te_h["eligible"].to_numpy(); te = te_h.loc[el].reset_index(drop=True)
    P = popgen.bank_means(te_b[wc.BANK_P][el]); C = popgen.bank_means(te_b[wc.BANK_C][el])
    tie = wc.rng_stream(SEED, wc.S_TIES, STAGE, c).random(len(te))
    extra = {}
    # nominal subset identical in regimes/futures to the shift populations (paired reference for X4)
    if WITH_SHIFT:
        sub = (te_h["regime"].to_numpy() < N_TEST_SHIFT)
        m = el & sub
        Pn = popgen.bank_means(te_b[wc.BANK_P][m][:, :F_SHIFT]); Cn = popgen.bank_means(te_b[wc.BANK_C][m][:, :F_SHIFT])
        extra["nominal_sub"] = (te_h.loc[m].reset_index(drop=True), Pn, Cn, te_b[wc.BANK_P][m][:, :F_SHIFT],
                                wc.rng_stream(SEED, wc.S_TIES, STAGE, c, 1).random(int(m.sum())), pack["cal"])
        for k, (name, (sh_h, sh_b, recal)) in enumerate(pack["shift"].items()):
            e2 = sh_h["eligible"].to_numpy()
            extra[name] = (sh_h.loc[e2].reset_index(drop=True), popgen.bank_means(sh_b[wc.BANK_P][e2]), popgen.bank_means(sh_b[wc.BANK_C][e2]),
                           sh_b[wc.BANK_P][e2], wc.rng_stream(SEED, wc.S_TIES, STAGE, c, 2 + k).random(int(e2.sum())), recal)
    out = suite.cohort_eval(pack["tr"], pack["cal"], te, P, C, te_b[wc.BANK_P][el], tie, c, SIZES, (("F6", F6),), CLASSES,
                            gate_sizes=(256, 1024), boot=200, want_frontier=True, extra_tests=extra)
    # history-level evidence for independent re-analysis: test features, bank means, and primary scores
    hl = te[["cohort", "regime", "history", *F6]].copy()
    for k in ("y0", "y1", "dose"):
        hl[f"P_{k}"] = P[k]; hl[f"C_{k}"] = C[k]
    hl["tie"] = tie
    for n in SIZES:
        tr = pack["tr"][pack["tr"]["regime"] < n].reset_index(drop=True)
        seed = 100000 * (c + 1) + 10 * n + 3
        sc, _ = suite.fit_scores(tr, {"test": te}, F6, "gbm", seed, extras=False)
        hl[f"gbm{n}_mu0"] = sc["test"]["mu0"]; hl[f"gbm{n}_mu1"] = sc["test"]["mu1"]
    out["hist"] = hl
    return out

from joblib import Parallel, delayed
acc = {k: [] for k in ("rank", "gate", "cal", "front", "fit")}
counts, hists = [], []
for i in range(0, len(COHORTS), 4):
    batch = COHORTS[i:i + 4]
    packs = {}
    for c in batch:
        packs[c] = gen_cohort(c); counts.append(packs[c]["counts"])
        print("generated cohort", c, packs[c]["counts"], f"t={time.time()-T0:.0f}s", flush=True)
    res = Parallel(n_jobs=4, backend="loky")(delayed(run_cohort)(c, packs[c]) for c in batch)
    for r in res:
        for k in acc:
            acc[k] += r[k]
        hists.append(r["hist"])
    for k, v in acc.items():
        pd.DataFrame(v).to_csv(f"{OUT}/{k}.csv.gz", index=False)
    pd.concat(hists).to_csv(f"{OUT}/test_history_level.csv.gz", index=False)
    pd.DataFrame(counts).to_csv(f"{OUT}/cohort_counts.csv", index=False)
    R["completed_cohorts"] = COHORTS[:i + len(batch)]; R["elapsed_s"] = time.time() - T0
    json.dump(R, open(f"{OUT}/C1_RECEIPT.json", "w"), indent=1, default=float)
    print("batch done", batch, f"t={time.time()-T0:.0f}s", flush=True)
import hashlib
R["outputs"] = {f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(OUT)) if f != "C1_RECEIPT.json"}
R["status"] = "completed"; R["elapsed_s"] = time.time() - T0
json.dump(R, open(f"{OUT}/C1_RECEIPT.json", "w"), indent=1, default=float)
print("C1 COMPLETE", PART, f"t={time.time()-T0:.0f}s")
