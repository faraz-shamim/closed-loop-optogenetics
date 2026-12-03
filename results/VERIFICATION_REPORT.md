# Independent verification report — OPTO-V3-EXT-20261116

Status: **all automated verification checks passed**. This report does not approve the work for submission. All evidence is simulated.

## What was verified, and how

| Layer | Check | Kernel / source | Result |
|-|-|-|-|
| Engine parity (development) | V3 Wilson–Cowan engine compared with the V2 seed tree on 192 histories | opto-v3-d0-engine-parity-a01 | Maximum difference 7.2e-15; 88/88 eligible outcomes identical |
| Independent forward solver (development) | SciPy `lfilter` reference simulator and endpoint, coded separately | D0 (`src/opto_v3/verify_wc.py`) | Duration exact on 34/34 branches; dose difference up to 7.7e-3 |
| Epileptor derivatives (development) | V3 right-hand side compared with installed TVB 2.10.0 | E0 / D2 | Difference 1.8e-15 |
| Epileptor step adequacy (confirmatory, pre-registered) | Heun sub-step 2 compared with sub-step 8 on 100 fresh regimes | C3-A, C3-B `EPI_ADEQUACY_GATE.json` | Passed for both controllers; all \|mean\| < 0.05 s-eq; eligibility agreement 0.97 |
| Gate decision re-derived | Pass/fail recomputed from the gate JSON | V2 | Matches for both controllers |
| P1–P3 from history-level data | Separate ranking, count- and dose-matching and t-interval code applied to saved GBM μ0/μ1 predictions and bank-P outcomes | opto-v3-v1-verify-a01 | 21/21 checks passed; maximum absolute discrepancy below 1e-15 |
| P1–P5 from per-cohort rows | Separate t intervals, Holm step-down, exact sign-flip enumeration | opto-v3-v2-verify-aggregate-a01 | All passed (80/80 checks in total) |
| Gate net-harm counts and coverage | Recomputed for nominal, both delays and sensor ×1.25, for four gates | V2 | All matched |
| C4 contrasts | Recomputed from C4 raw rank rows | V2 | All 8 means matched |
| Units, signs, uniqueness | ATE positive in model s; durations within [0, 10]; one row per history | V1 | Passed |
| Manuscript numbers | 118 printed values recomputed from `RESULTS_LEDGER.json` at the printed precision | opto-v3-r1-render-a01 (`CLAIMS_CHECK.csv`) | First run: 3 rounding mismatches, corrected in the text. Final run: see `R1_MANIFEST.json` (claims_failed) |
| Input completeness | Every input receipt has status `completed`; cohort lists are complete (WC 0–19, Epileptor 0–11, C4 0–7) | A1 (assertion), local receipt inspection | Passed; no failures, exclusions or reruns |

## What was not independently verified

- **Forward simulation and learner fitting in the confirmatory kernels.** These were not re-executed by a separate implementation. They rely on the development-phase parity and reference checks and on hash-pinned source code. The D0 reference agreed exactly on duration, but only for the 1 ms Wilson–Cowan engine. The Epileptor has no second integrator in the confirmatory phase beyond the sub-step adequacy gate. A development comparison against an independent Euler–Maruyama solver showed a median absolute difference of 0.06 s-eq per branch, with some branches differing by up to 1.45 s-eq.
- **Secondary tables beyond those listed.** These come from the same A1 code path that produced the verified primaries. They were not recomputed separately.
- **When the verification code was written.** V2 and the R1 claim check were written after the confirmatory results were seen (deviation 4). V1 was written before the confirmatory kernels were pushed.

## Known analysis caveats found during verification

1. `violation_p_exceeds_delta0.10` in T5 is uninformative when no violations occur (it is trivially 1). It is not used; the Clopper–Pearson upper bound is reported instead.
2. `ltt_certified` counts certified slices (0–5); it is not an indicator.
3. P4's interval is very narrow (SE 0.0007 s-eq). This is consistent with near-zero benefit heterogeneity under controller A, and V2 confirmed it from per-cohort rows. The effect is nevertheless tiny in absolute terms.
4. The A1 run that produced the ledger is version 2 (main_sha256 f4291fd7…). Version 1 crashed before writing any ledger (deviation 1).
