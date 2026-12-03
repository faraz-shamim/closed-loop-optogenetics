"""C3 - CONFIRMATORY second-model experiment (pre-registered protocol, seed stage 100/200).
Slug suffix selects the controller:
  ...-ctla-... : controller A, phase pi, act_scale 0.1 - fixed a priori before any Epileptor outcome (primary P4)
  ...-ctlb-... : controller B, phase 0,  act_scale 0.1 - selected in development (D2) from a 6-cell scan on
                 privileged-opportunity size; secondary, labelled development-selected.
Steps: (1) fresh-seed numerical adequacy re-check (Heun sub 2 vs sub 8) with the frozen gate;
(2) 12 fresh Epileptor cohorts: train 1024 / cal 256 / test 256 regimes x 4 histories, P16 + C16;
(3) zero-shot transfer: Wilson-Cowan models trained on the C1 training data of the same cohort index
    (regenerated deterministically from the same seeds) applied unchanged to the Epileptor test histories.
"""
import json, math, os, sys, time, hashlib
import numpy as np, pandas as pd
CTL = "B" if "-ctlb-" in KERNEL_SLUG else "A"
OUT = "/kaggle/working/" + ("c3" if CTL == "A" else "c3b"); os.makedirs(OUT, exist_ok=True)
from optoalloc import wc, epi, popgen, suite, evalpol as E
from optoalloc import PROTOCOL_ID
from optoalloc.features import F6
SEED, STAGE_EPI, STAGE_WC = 261116, 200, 100
S_LFP = 6.75                      # frozen in D2 (rule recorded there)
CFG = {"model": "epi", "s_lfp": S_LFP, "act_scale": 0.1, "phase": math.pi if CTL == "A" else 0.0}
COHORTS = list(range(12))
N_TRAIN, N_CAL, N_TEST, HPR, FP, FC = 1024, 256, 256, 4, 16, 16
GATE = {"rule": "pass iff, on 100 fresh regimes x 2 histories x 4 paired futures, regime-clustered mean differences "
                "(sub2 minus sub8) of untreated duration, treated duration and benefit each have |mean| < 0.05 "
                "s-eq and eligibility agreement >= 0.95; fixed before any confirmatory Epileptor outcome",
        "stage": 201}
T0 = time.time()
R = {"kernel": KERNEL_SLUG, "package_sha256": PACKAGE_SHA256, "main_sha256": MAIN_SHA256, "stage": "confirmatory",
     "protocol": PROTOCOL_ID, "controller": CTL, "config": CFG, "cohorts": COHORTS, "seed_stage": STAGE_EPI,
     "design": {"train": N_TRAIN, "cal": N_CAL, "test": N_TEST, "hpr": HPR, "P": FP, "C": FC}}
def save():
    R["elapsed_s"] = time.time() - T0
    json.dump(R, open(f"{OUT}/C3_RECEIPT.json", "w"), indent=1, default=float)

# - (1) adequacy gate
from joblib import Parallel, delayed
agg = lambda z, k: z.reshape(-1, k, z.shape[-1]).sum(axis=1) / math.sqrt(k)
def gate_chunk(regs):
    import numba; numba.set_num_threads(1)
    sets = {s: epi.Setup(s, S_LFP, CFG["act_scale"], CFG["phase"]) for s in (2, 8)}
    rows = []
    for reg in regs:
        par = epi.draw_parameters(wc.rng_stream(SEED, wc.S_PARAM, GATE["stage"], 0, 0, reg))
        for hi in range(2):
            nb = epi.burn_samples(wc.rng_stream(SEED, epi.S_BURN, GATE["stage"], 0, 0, reg, hi))
            zf = wc.rng_stream(SEED, wc.S_PRE, GATE["stage"], 0, 0, reg, hi).standard_normal((nb * 8, 4))
            zfut = wc.rng_stream(SEED, wc.S_FUT, GATE["stage"], 0, 0, reg, hi, 1).standard_normal((4, 10000 * 8, 4))
            res = {}
            for s, st in sets.items():
                pre = epi.history_prefix(st, par, nb, agg(zf, 8 // s))
                res[s] = (pre["eligible"], epi.history_bank(st, par, pre, np.stack([agg(zfut[f], 8 // s) for f in range(4)])) if pre["eligible"] else None)
            rec = {"regime": reg, "history": hi, "elig2": res[2][0], "elig8": res[8][0]}
            if res[2][0] and res[8][0]:
                a, b = res[2][1], res[8][1]
                rec.update({"d_y0": float(np.mean(a[:, 0, 0] - b[:, 0, 0])), "d_y1": float(np.mean(a[:, 1, 0] - b[:, 1, 0])),
                            "d_tau": float(np.mean((a[:, 0, 0] - a[:, 1, 0]) - (b[:, 0, 0] - b[:, 1, 0])))})
            rows.append(rec)
    return rows
G = pd.DataFrame([r for p in Parallel(n_jobs=4)(delayed(gate_chunk)(list(range(i, i + 10))) for i in range(0, 100, 10)) for r in p])
G.to_csv(f"{OUT}/adequacy_rows.csv", index=False)
gm = G.dropna().groupby("regime")[["d_y0", "d_y1", "d_tau"]].mean()
gate = {k: E.t_interval(gm[k].to_numpy()) for k in gm}
gate["eligibility_agreement"] = float((G.elig2 == G.elig8).mean())
gate["passed"] = bool(all(abs(gate[k]["mean"]) < 0.05 for k in ("d_y0", "d_y1", "d_tau")) and gate["eligibility_agreement"] >= 0.95)
R["gate_result"] = {**GATE, **gate}
json.dump(R["gate_result"], open(f"{OUT}/EPI_ADEQUACY_GATE.json", "w"), indent=1, default=float)
print(json.dumps(R["gate_result"], indent=1, default=float), flush=True); save()

#- (2) Epileptor cohorts
def gen(c):
    tr_h, tr_b = popgen.generate(SEED, STAGE_EPI, c, "train", N_TRAIN, HPR, [(wc.BANK_ASSIGNED, 1)], shift=CFG, sub=2, n_jobs=4, want_ext=False)
    ca_h, ca_b = popgen.generate(SEED, STAGE_EPI, c, "cal", N_CAL, HPR, [(wc.BANK_ASSIGNED, 1)], shift=CFG, sub=2, n_jobs=4, want_ext=False)
    te_h, te_b = popgen.generate(SEED, STAGE_EPI, c, "test", N_TEST, HPR, [(wc.BANK_P, FP), (wc.BANK_C, FC)], shift=CFG, sub=2, n_jobs=4, want_ext=False)
    wtr_h, wtr_b = popgen.generate(SEED, STAGE_WC, c, "train", 256, HPR, [(wc.BANK_ASSIGNED, 1)], n_jobs=4, want_ext=False)
    counts = {"cohort": c, "train_hist": len(tr_h), "train_elig": int(tr_h.eligible.sum()), "cal_elig": int(ca_h.eligible.sum()),
              "test_hist": len(te_h), "test_elig": int(te_h.eligible.sum()),
              "fail_train": float(np.nansum(tr_b[wc.BANK_ASSIGNED][:, :, :, 5])),
              "fail_test": float(np.nansum(te_b[wc.BANK_P][:, :, :, 5]) + np.nansum(te_b[wc.BANK_C][:, :, :, 5])),
              "prefix_fail": int((tr_h.prefix_fail >= 0).sum() + (ca_h.prefix_fail >= 0).sum() + (te_h.prefix_fail >= 0).sum())}
    return {"tr": suite.assigned_table(tr_h, tr_b[wc.BANK_ASSIGNED]), "cal": suite.assigned_table(ca_h, ca_b[wc.BANK_ASSIGNED]),
            "te_h": te_h, "te_b": te_b, "wtr": suite.assigned_table(wtr_h, wtr_b[wc.BANK_ASSIGNED]), "counts": counts}

def run(c, pk):
    import numba; numba.set_num_threads(1)
    te_h, te_b = pk["te_h"], pk["te_b"]
    el = te_h["eligible"].to_numpy(); te = te_h.loc[el].reset_index(drop=True)
    P = popgen.bank_means(te_b[wc.BANK_P][el]); C = popgen.bank_means(te_b[wc.BANK_C][el])
    tie = wc.rng_stream(SEED, wc.S_TIES, STAGE_EPI, c).random(len(te))
    out = suite.cohort_eval(pk["tr"], pk["cal"], te, P, C, te_b[wc.BANK_P][el], tie, c, (64, 256, 1024), (("F6", F6),),
                            ("ridge", "gbm"), gate_sizes=(256,), boot=200, want_frontier=True)
    zs = []
    for cls in ("ridge", "gbm"):
        seed = 100000 * (c + 1) + 2560 + (0 if cls == "ridge" else 3)
        sc, _ = suite.fit_scores(pk["wtr"], {"epi": te}, F6, cls, seed)
        zs += suite.eval_rankings(sc["epi"], P, C, tie, {"cohort": c, "n_train": 256, "cls": cls, "fs": "F6", "pop": "epi_zero_shot"})
    out["zero"] = zs
    return out

acc = {k: [] for k in ("rank", "gate", "cal", "front", "fit", "zero")}
counts = []
for i in range(0, len(COHORTS), 4):
    batch = COHORTS[i:i + 4]
    packs = {c: gen(c) for c in batch}
    for c in batch:
        counts.append(packs[c]["counts"]); print("generated", packs[c]["counts"], f"t={time.time()-T0:.0f}s", flush=True)
    for r in Parallel(n_jobs=4, backend="loky")(delayed(run)(c, packs[c]) for c in batch):
        for k in acc:
            acc[k] += r[k]
    for k, v in acc.items():
        pd.DataFrame(v).to_csv(f"{OUT}/{'zero_shot' if k == 'zero' else k}.csv.gz", index=False)
    pd.DataFrame(counts).to_csv(f"{OUT}/cohort_counts.csv", index=False)
    R["completed_cohorts"] = COHORTS[:i + len(batch)]; save()
R["outputs"] = {f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(OUT)) if f != "C3_RECEIPT.json"}
R["status"] = "completed"; save()
print("C3 COMPLETE", CTL, f"t={time.time()-T0:.0f}s")
