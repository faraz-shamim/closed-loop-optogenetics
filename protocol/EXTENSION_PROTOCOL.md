# Pre-registered extension protocol OPTO-V3-EXT-20261116

Frozen 17 November 2026, before any confirmatory kernel was pushed. Nothing below was changed after confirmatory
outcomes existed; any later deviation is recorded in `protocol/DEVIATIONS.md` with its time and reason.

## 0. Status of prior evidence
All V1/V2 results, and the V3 development kernels D0, D1, D2, E0 (seed stages 10–24, 90–91), are **development
evidence**. They chose the hypotheses, learners, controller B and the gate thresholds below. Confirmatory data use
seed stages 100, 101, 200, 201 in namespace `OPTO_V3_20261116`, which no development kernel touched.

## 1. Development findings that shaped the design (development evidence, not claims)
- D0: the V3 engine reproduces the V2 seed tree (192 histories, max difference 7.2e-15) and agrees with an
  independently coded reference on all 34 branches tested (duration exact; dose difference up to 7.7e-3 in long saturated branches).
- D1/D2: the Wilson–Cowan task is **not step-converged at the published 1 ms step**: untreated duration changes by about
  −1.0 model s (SE 0.09) between h = 1 ms and h = 0.25 ms; the benefit difference was −0.19 (SE 0.09). The 1 ms model is
  the published discrete-time controller model and remains the primary task; C4 tests robustness of conclusions at 0.25 ms.
- D1: with a fair learner (same features, model class, grid, folds), benefit ranking beat prognosis ranking by
  about 0.04–0.05 model s at n = 256 and 0.13 at n = 1024 (GBM, six development cohorts); prognosis ranking was worse
  than random under dose matching. The six added controller-aware features gave no gain and are dropped.
- D1: 25 ms feedback delay makes enabling the controller harmful on average (ATE −1.25 model s).
- D2: Epileptor (TVB 2.10.0 defaults, derivative parity 1.8e-15) is step-converged at Heun sub-step 2 (ATE change
  0.008 ± 0.008 vs sub-step 8). With controller A (fixed a priori, phase π) benefit heterogeneity is nearly absent
  (variance of true benefit 0.0047 s-eq², privileged ceiling gain ≈ 0.02–0.03). Controller B (phase 0) was the
  largest-opportunity cell of a 6-cell scan and is therefore **development-selected**.

## 2. Hypotheses, estimands and primary family (Holm, family-wise α = 0.05; intervals at 99%)
Unit of inference: one complete cohort (fresh regimes, training, calibration and evaluation). Within a cohort each
eligible test history contributes its mean over the independent evaluation bank P; histories are weighted equally.
Contrast = first policy minus second (model seconds; lower duration is better; negative favours the first).
Intervals: two-sided t across cohorts; sign-flip randomisation p values reported alongside.

| ID | Contrast | Population |
|-|-|-|
| P1 | T-benefit − prognosis ranking, GBM, n = 256, count-matched 50% | WC, 20 cohorts |
| P2 | same, dose-matched at 50% of the always-enable mean delivered input | WC, 20 cohorts |
| P3 | same as P1 with n = 1024 | WC, 20 cohorts |
| P4 | same as P1 | Epileptor controller A, 12 cohorts (only if its adequacy gate passes) |
| P5 | certified (LTT) gate − never-enable duration, GBM, n = 256 | WC under 25 ms feedback delay, 20 cohorts |

Fairness: prognosis = m0 (the untreated-arm model); T-benefit = m0 − m1. Both arms are fitted by the identical
routine (same six pre-action features, model class, fixed grid, regime-grouped 4-fold CV, regime-averaged MSE).
Practical relevance: the 0.25 model-second scale from V2. A claim of **practical** relevance requires the 99%
interval to exclude ±0.25 in the favourable direction; a claim of **practical equivalence** requires it inside ±0.25.

## 3. Secondary (descriptive, no multiplicity claim)
Ridge versions; S-, DR-, label-matched prognosis (trained on the never-observed untreated outcome, privileged), permuted-
assignment negative control, V2-specification comparator (interaction Ridge benefit vs depth-3 forest prognosis);
learning curves n = 64/256/1024; whole outcome–dose and outcome–count frontiers; privileged references (bank-C benefit,
prognosis, inverse prognosis); calibration slope/ECE; gates at n = 256 and 1024 (point, bootstrap 10th percentile [V2],
isotonic AIPW recalibration, conformal-ITE, LTT at δ = 0.10 over 5 calibration-score slices, LTT+novelty filter,
LTT re-certified on labelled data from the shifted deployment); nine deployment shifts (noise 0.05, delay 10 and 25 ms,
10% missing, sensor gain 0.75/1.25, actuator gain 0.75, P + 0.2, τ × 1.1); Epileptor controller B; zero-shot transfer
of WC-trained models to Epileptor; C4 refined-step replication (8 cohorts).

LTT guarantee statement: with regimes exchangeable between calibration and deployment and the known 0.5 assignment
probability, P(some certified slice has non-positive mean benefit) ≤ 0.10 under a t approximation. Empirical check:
proportion of cohorts whose selected set has negative mean benefit in bank P, with exact binomial interval. No
guarantee is claimed under shift.

## 4. Design and resources
WC: 20 cohorts × (1024 train, 256 calibration, 256 test regimes) × 4 histories; P32 + C32 paired futures; shift
populations 128 test regimes, P16 + C16, plus 256 labelled shifted calibration regimes. Five kernels × 4 cohorts.
Epileptor: 12 cohorts per controller, 1024/256/256 regimes, P16 + C16, Heun sub-step 2. C4: 8 cohorts at sub-step 4.
CPU only (4 vCPU Kaggle, private). Stopping: each kernel runs once; a platform failure may be rerun with identical
source/seeds up to two times; no cohort is added, dropped or replaced based on outcomes. Missing cohorts are reported.

## 5. Empirical bridge
Closed on existing evidence (`v2/EMPIRICAL_ACCESS_DISPOSITION_20261021.md`); no empirical treatment-benefit claim.
