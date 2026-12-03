# Learning whom to stimulate in closed-loop optogenetics

Code, pre-registered protocol, saved results and manuscript for a simulation study of event allocation in closed-loop optogenetics. The study compares ranking events by predicted treatment benefit against ranking by predicted untreated severity (prognosis). It uses count- and dose-matched allocation and certified abstention, and tests these in two neural-mass simulators: a Wilson–Cowan model and an independently implemented Epileptor. All evidence is simulated; no biological efficacy is claimed.

Authors: Faraz Shamim (KIST Medical College and Teaching Hospital), f.raz.sh10@gmail.com
         Raziya Akhtar Hussain (KIST Medical College and Teaching Hospital), raziya.hussain2027@gmail.com
         Rohan Gurung (KIST Medical College and Teaching Hospital), gurungrohan98053@gmail.com
         Durgadatta Bhattarai (KIST Medical College and Teaching Hospital), durgadatta13579@gmail.com
## Repository layout

| Path | Content |
|-|-|
| `src/optoalloc/` | Simulators (`wc.py`, `epi.py`), features, learners, allocation and evaluation, abstention gates, population generation, and an independent reference endpoint (`verify_wc.py`) |
| `kernels/` | Main scripts of the Kaggle kernels. Development: `d1_*`, `d2_*`, `e0_*`. Confirmatory: `c1_*`, `c3_*`, `c4_*`. Analysis: `a1_*`. Figures: `f1_*`. Verifiers: `verify_*`. Rendering and claim check: `r1_*` |
| `orchestration/` | `build_kernel.py` assembles a self-contained private Kaggle script kernel (package source embedded and hashed); `make_render.py` embeds the paper sources into the render kernel |
| `protocol/` | Frozen pre-registered protocol (SHA-256 in `PROTOCOL_SHA256.txt`, quoted in the manuscript), experiment registry and deviations |
| `results/` | Saved outputs of every completed kernel: receipts, per-cohort tables, the results ledger (`a1-analysis/a1/RESULTS_LEDGER.json`), figure files, verification outputs and the run registry |
| `paper/` | Manuscript and supplement (Markdown sources and Word files), figures with source data, `claims.csv` (each printed number mapped to its ledger key) and the docx build scripts |

## Main results (from `results/a1-analysis/a1/T1_primary_family.csv`)

| Contrast | Mean (99% CI) |
|-|-|
| Benefit − prognosis ranking, Wilson–Cowan, 256 training regimes, count-matched | −0.055 model s (−0.097 to −0.012) |
| Same, dose-matched | −0.127 (−0.165 to −0.089) |
| Same, 1024 training regimes | −0.123 (−0.150 to −0.096) |
| Same, Epileptor with the a priori controller | +0.023 s-eq (+0.021 to +0.025) |
| Certified (LTT) gate − never-enable, 25 ms feedback delay | +0.152 model s (+0.019 to +0.286) |

Negative values favour the first policy. All five contrasts were significant after Holm correction. The three Wilson–Cowan intervals lie within the pre-specified ±0.25 practical-relevance band.

## Reproducing the study

All simulation and numerical analysis was run in private Kaggle CPU kernels (4 vCPU, Python 3.13, NumPy, SciPy, Numba, scikit-learn, TVB 2.10.0 for Epileptor parity). The code refuses to run numerical work outside Kaggle (`wc.require_kaggle`).

1. Install the Kaggle CLI and set your username: `export KAGGLE_OWNER=<your-kaggle-username>`.
2. Build a kernel, for example `python orchestration/build_kernel.py <slug> "<title>" c1_wc_confirm.py`, and push it with `kaggle kernels push -p build/<slug>`. Downstream kernels take upstream kernels as inputs: `--sources owner/slug1,owner/slug2`.
3. Order: the confirmatory kernels (`c1_wc_confirm.py` with slug suffixes `-a` to `-e` selecting cohorts 0–19; `c3_epi_confirm.py` with `-ctla`/`-ctlb`; `c4_wc_refined.py`), then `a1_analysis.py`, then `f1_figures.py` and the two verifiers, then `python orchestration/make_render.py` followed by `r1_render.py`.
4. Random streams are keyed by the fixed seed namespace in `src/optoalloc/wc.py`, the seed stage, cohort, split, regime, history and bank, so reruns should reproduce the simulated outcomes. Bitwise identity of a complete rerun has not been tested.

Saved outputs in `results/` keep their original Kaggle run identifiers (see `results/RUN_REGISTRY.csv`). One output label differs from the current code: `prog_rf_v2` in the saved tables corresponds to `prog_rf_ref`, and `v2spec_sben_minus_rfprog` to `refspec_sben_minus_rfprog` (the reference-specification comparator).

The Word manuscript is built from `paper/manuscript.md` with `python paper/build_manuscript_docx.py` (requires `python-docx`, `pillow` and `lxml`). On Windows, `paper/render_word_pdf.ps1` exports a PDF using Microsoft Word.

The Wilson–Cowan simulator reimplements the published closed-loop model equations of Zaaimi et al. (2023, Nat Biomed Eng, doi:10.1038/s41551-022-00945-8). No third-party source code is redistributed here.

## Licence

Code: MIT (see `LICENSE`). Manuscript text, figures and result data: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

## Citation

See `CITATION.cff`. The manuscript is unpublished.
