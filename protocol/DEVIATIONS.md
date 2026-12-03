# Protocol deviations and implementation notes (OPTO-V3-EXT-20261116)

| # | Deviation or note | Effect on estimands or decisions |
|-|-|-|
| 1 | The first A1 run (version 1) stopped with an AttributeError: pandas `itertuples` cannot expose a column name containing ".". Only that ledger-writing loop was changed, to dictionary records, and version 2 was run. Version 1 had already printed the primary table to its log; that table was not used. | None. Estimands, data and statistics code were unchanged. The primary values in version 2 were confirmed by V1 and V2. |
| 2 | The A1 field `violation_p_exceeds_delta0.10` is the binomial tail P(X ≥ k). With k = 0 it is trivially 1 and carries no information. | We report the Clopper–Pearson upper bound (`violation_hi`) instead. |
| 3 | The LTT field `ltt_certified` stores the number of certified slices (0–5), not a 0/1 indicator. | Reported as the mean number of certified slices. |
| 4 | The verification kernel V2 and the per-claim ledger check in R1 were written after the confirmatory results were seen. They add checks and change no estimate. V1, which checks P1–P3, was written before confirmation. | Verification of P4, P5 and the gate counts is post hoc but independent of the analysis code. |
| 5 | The confirmatory, analysis, figure, verification and rendering kernels ran under a second private Kaggle account (farazsha, a teammate account), not the account used for the development runs. Source code and seeds are hash-recorded. | None. |
| 6 | Kaggle derived the slug `opto-v3-v2-verify-aggregate-a01` from the kernel title. The receipt records the requested slug `opto-v3-v2-verify-agg-a01`. | None; both are listed in the run registry. |
| 7 | Figures went through five render iterations to fix layout only (label overlap and a sign convention in Figure 5a, which is now shown as reduction versus random). | None. All plotted values are copied from A1 tables. |

