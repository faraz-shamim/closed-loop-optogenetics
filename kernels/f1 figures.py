"""F1 - publication figures and per-figure source tables, drawn only from the saved A1 outputs (no recomputation of
any estimate; every plotted number is a row of an A1 table, copied into figN_source.csv)."""
import glob, hashlib, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "/kaggle/working/f1"; os.makedirs(OUT, exist_ok=True)
A1 = os.path.dirname(glob.glob("/kaggle/input/**/a1/RESULTS_LEDGER.json", recursive=True)[0])
rd = lambda f: pd.read_csv(f"{A1}/{f}")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 150})
# Okabe-Ito
COL = {"tben": "#0072B2", "prog": "#D55E00", "oracle_tau": "#000000", "oracle_prog": "#999999", "perm": "#CC79A7",
       "random": "#009E73", "dr": "#56B4E9", "sben": "#E69F00", "tprog1": "#F0E442"}
LAB = {"tben": "T-learner benefit", "prog": "Prognosis (m0)", "oracle_tau": "Privileged benefit (bank C)",
       "oracle_prog": "Privileged prognosis", "perm": "Permuted-assignment control", "random": "Random allocation",
       "dr": "DR-learner benefit", "sben": "S-learner benefit", "tprog1": "Treated-arm prognosis (m1)"}
SAVED = {}
def save(fig, name, src):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight")
    src.to_csv(f"{OUT}/{name}_source.csv", index=False); plt.close(fig); SAVED[name] = len(src)

# -- Figure 1: primary family forest plot
T1 = rd("T1_primary_family.csv")
lab = {"P1": "P1  WC, n=256, count-matched", "P2": "P2  WC, n=256, dose-matched", "P3": "P3  WC, n=1024, count-matched",
       "P4": "P4  Epileptor (controller A), n=256", "P5": "P5  WC + 25 ms delay: LTT gate − never"}
fig, ax = plt.subplots(figsize=(6.3, 2.5))
ax.axvspan(-0.25, 0.25, color="#eeeeee", zorder=0)
ax.axvline(0, color="k", lw=0.6)
for i, r in enumerate(T1.itertuples()):
    y = len(T1) - 1 - i
    ax.errorbar(r.mean, y, xerr=[[r.mean - r.lo], [r.hi - r.mean]], fmt="o", color="#0072B2" if r.id != "P5" else "#D55E00", ms=4, capsize=2, lw=1)
    ax.text(0.40, y, f"{r.mean:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  Holm p={r.p_holm:.2g}", va="center", fontsize=6.5)
ax.set_yticks(range(len(T1))); ax.set_yticklabels([lab[k] for k in T1.id[::-1]])
ax.set_xlim(-0.35, 0.95); ax.set_xlabel("Contrast (model seconds or second-equivalents; negative favours first policy)")
ax.set_title("Primary family, 99% cohort-clustered t intervals (Holm, family-wise α = 0.05)", loc="left")
ax.text(0, len(T1) - 0.45, "±0.25 practical scale", ha="center", va="bottom", fontsize=6.5, color="#666666")
ax.set_ylim(-0.6, len(T1) - 0.2)
save(fig, "fig1_primary_family", T1)

# -- Figure 2: outcome-dose frontiers
T4 = {m: rd(f"T4_{m}_population.csv") for m in ("wc", "epi", "epib")}
panels = [("wc", 256, "Wilson–Cowan, n = 256"), ("wc", 1024, "Wilson–Cowan, n = 1024"), ("epib", 1024, "Epileptor, controller B, n = 1024")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
srcs = []
for ax, (m, n, title) in zip(axs, panels):
    F = rd(f"T9_{m}_frontier_mean.csv"); F = F[(F.cls == "gbm") & (F.n_train == n)]
    p = T4[m][T4[m]["pop"] == "test"].iloc[0]
    ax.plot([0, 1], [p.never_mean, p.always_mean], color=COL["random"], lw=1, ls="--", label=LAB["random"])
    for k in ("oracle_tau", "tben", "prog", "perm", "oracle_prog"):
        d = F[F.kind == k].sort_values("u")
        if len(d):
            ax.plot(d.u, d.dur_by_dose_mean, color=COL[k], lw=1.2 if k in ("tben", "prog") else 0.9,
                    ls=":" if k.startswith("oracle") else "-", label=LAB[k])
            ax.fill_between(d.u, d.dur_by_dose_mean - d.dur_by_dose_sem, d.dur_by_dose_mean + d.dur_by_dose_sem, color=COL[k], alpha=0.15, lw=0)
            srcs.append(d.assign(model=m))
    ax.set_title(title, loc="left")
axs[0].set_ylabel("Mean duration (model s / s-eq)")
fig.supxlabel("Delivered input as a fraction of always-enable input (dose-matched allocation)", fontsize=8, y=0.04)
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
save(fig, "fig2_dose_frontiers", pd.concat(srcs))

# -- Figure 3: learning curves (gain over random, q = 0.5)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=False)
srcs = []
for ax, (m, match, title) in zip(axs, [("wc", "count", "WC, count-matched"), ("wc", "dose", "WC, dose-matched"), ("epib", "count", "Epileptor B, count-matched")]):
    T2 = rd(f"T2_{m}_gain_vs_random.csv")
    d = T2[(T2["pop"] == "test") & (T2.q == 0.5) & (T2["match"] == match) & (T2.cls == "gbm")]
    for k in ("oracle_tau", "tben", "dr", "sben", "prog", "perm"):
        e = d[d.kind == k].sort_values("n_train")
        if len(e):
            ax.errorbar(np.log2(e.n_train), e["mean"], yerr=[e["mean"] - e.lo, e.hi - e["mean"]], color=COL[k], marker="o", ms=3, lw=1, capsize=2,
                        ls=":" if k == "oracle_tau" else "-", label=LAB[k])
            srcs.append(e.assign(model=m))
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(np.log2([64, 256, 1024])); ax.set_xticklabels(["64", "256", "1024"])
    ax.set_title(title, loc="left"); ax.set_xlabel("Training regimes")
axs[0].set_ylabel("Duration reduction vs random\n(model s or s-eq; higher is better)")
h_, l_ = axs[2].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.14))
fig.tight_layout()
save(fig, "fig3_learning_curves", pd.concat(srcs))

# -- Figure 4: gates under deployment shift
T6 = rd("T6_wc_gate_duration_contrasts.csv"); T5 = rd("T5_wc_gates.csv")
order = ["test", "nominal_sub", "noise005", "missing010", "sgain075", "sgain125", "again075", "dP+02", "tau110", "delay010", "delay025"]
names = {"test": "nominal", "nominal_sub": "nominal (n=128)", "noise005": "noise 0.05", "missing010": "10% missing", "sgain075": "sensor ×0.75",
         "sgain125": "sensor ×1.25", "again075": "actuator ×0.75", "dP+02": "P + 0.2", "tau110": "τ × 1.1", "delay010": "delay 10 ms", "delay025": "delay 25 ms"}
gates = [("always", "#009E73"), ("point", "#999999"), ("boot_q10", "#E69F00"), ("ltt", "#0072B2"), ("ltt_ood", "#56B4E9"), ("ltt_recal", "#CC79A7")]
gl = {"always": "Always enable", "point": "Point gate", "boot_q10": "Bootstrap 10th percentile", "ltt": "LTT certified",
      "ltt_ood": "LTT + novelty filter", "ltt_recal": "LTT re-certified on shifted data"}
d = T6[(T6.cls == "gbm") & (T6.n_train == 256) & (T6.minus == "never")]
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
ax = axs[0]; w = 0.13
for j, (g, c) in enumerate(gates):
    e = d[d.gate == g].set_index("pop").reindex(order)
    x = np.arange(len(order)) + (j - 2.5) * w
    ax.errorbar(x, e["mean"], yerr=[e["mean"] - e.lo, e.hi - e["mean"]], fmt="o", ms=2.5, color=c, lw=0.8, capsize=0, label=gl[g])
ax.axhline(0, color="k", lw=0.5)
ax.set_ylabel("Duration minus never-enable\n(model s; 95% t intervals)"); ax.set_title("a  Gate outcome under deployment shift (GBM, n = 256, 20 cohorts)", loc="left")
ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper left")
ax.set_ylim(-0.8, 1.6)
h = T5[(T5.cls == "gbm") & (T5.n_train == 256) & T5.gate.isin(["point", "boot_q10", "ltt", "ltt_recal"])].pivot_table(index="pop", columns="gate", values="cohorts_selected_set_net_harmful").reindex(order)
ax = axs[1]
for j, g in enumerate(["point", "boot_q10", "ltt", "ltt_recal"]):
    ax.bar(np.arange(len(order)) + (j - 1.5) * 0.18, h[g].fillna(0), width=0.18, color=dict(gates)[g], label=gl[g])
ax.set_ylabel("Cohorts with net-\nharmful selected set"); ax.set_title("b  Net-harm events (of 20 cohorts)", loc="left")
ax.legend(frameon=False, fontsize=6, ncol=4, loc="upper left"); ax.set_ylim(0, 26)
ax.set_xticks(range(len(order))); ax.set_xticklabels([names[p] for p in order], rotation=35, ha="right")
fig.tight_layout()
save(fig, "fig4_gates_under_shift", d[d.gate.isin(dict(gates))].merge(T5[(T5.cls == "gbm") & (T5.n_train == 256)][["pop", "gate", "coverage_mean", "cohorts_selected_set_net_harmful", "cohorts_with_selection", "ltt_certified_mean"]], on=["pop", "gate"], how="left"))

# -- Figure 5: cross-model comparison and transfer
rows = []
for m, lbl in (("wc", "WC 1 ms"), ("epi", "Epileptor\nA"), ("epib", "Epileptor\nB")):
    T3 = rd(f"T3_{m}_contrasts.csv")
    for c in ("oracle_tau_minus_random", "tben_minus_random", "prog_minus_random"):
        r = T3[(T3["pop"] == "test") & (T3.q == 0.5) & (T3["match"] == "count") & (T3.cls == "gbm") & (T3.n_train == 256) & (T3.contrast == c)].iloc[0]
        rows.append({"model": lbl, "contrast": c, "mean": r["mean"], "lo": r.lo, "hi": r.hi, "n": r.n, "level": r.level, "source": f"T3_{m}_contrasts.csv"})
C4 = rd("T12_wc_refined_step_sensitivity.csv")
for c in ("oracle_tau_minus_random", "tben_minus_random", "prog_minus_random"):
    r = C4[C4.name == f"{c}.count"].iloc[0]
    rows.append({"model": "WC 0.25 ms\n(C4)", "contrast": c, "mean": r["mean"], "lo": r.lo, "hi": r.hi, "n": r.n, "level": r.level, "source": "T12_wc_refined_step_sensitivity.csv"})
S = pd.DataFrame(rows)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axs[0]; models = list(dict.fromkeys(S.model))
cl = {"oracle_tau_minus_random": ("oracle_tau", "Privileged benefit"), "tben_minus_random": ("tben", "T-learner benefit"), "prog_minus_random": ("prog", "Prognosis")}
for j, (c, (k, l)) in enumerate(cl.items()):
    e = S[S.contrast == c].set_index("model").reindex(models)
    x = np.arange(len(models)) + (j - 1) * 0.25
    ax.bar(x, -e["mean"], width=0.25, color=COL[k], label=l)
    ax.errorbar(x, -e["mean"], yerr=[e.hi - e["mean"], e["mean"] - e.lo], fmt="none", color="k", lw=0.7, capsize=1.5)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(models))); ax.set_xticklabels(models)
ax.set_ylabel("Reduction vs random (model s / s-eq)"); ax.set_title("a  Within-simulator ranking value (n = 256, 50%)", loc="left")
ax.legend(frameon=False, fontsize=6)
zs = []
for m, lbl in (("epi", "Epileptor A"), ("epib", "Epileptor B")):
    Z = rd(f"T11_{m}_zero_shot_transfer.csv")
    for k in ("oracle_tau", "tben", "prog"):
        r = Z[(Z["match"] == "count") & (Z.q == 0.5) & (Z.cls == "gbm") & (Z.n_train == 256) & (Z.kind == k)].iloc[0]
        zs.append({"model": lbl, "kind": k, "gain_mean": r["mean"], "lo": r.lo, "hi": r.hi, "n": r.n, "source": f"T11_{m}_zero_shot_transfer.csv"})
Zs = pd.DataFrame(zs); ax = axs[1]
for j, k in enumerate(("oracle_tau", "tben", "prog")):
    e = Zs[Zs.kind == k]; x = np.arange(2) + (j - 1) * 0.25
    ax.bar(x, e.gain_mean, width=0.25, color=COL[k]); ax.errorbar(x, e.gain_mean, yerr=[e.gain_mean - e.lo, e.hi - e.gain_mean], fmt="none", color="k", lw=0.7, capsize=1.5)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks([0, 1]); ax.set_xticklabels(["Epileptor A", "Epileptor B"])
ax.set_ylabel("Reduction vs random (s-eq)"); fig.subplots_adjust(wspace=0.35); ax.set_title("b  Zero-shot WC→Epileptor transfer", loc="left")
save(fig, "fig5_cross_model", pd.concat([S.assign(panel="a"), Zs.assign(panel="b")]))

man = {f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(OUT))}
json.dump({"kernel": KERNEL_SLUG, "main_sha256": MAIN_SHA256, "a1_dir": A1, "figures": SAVED, "files": man}, open(f"{OUT}/F1_MANIFEST.json", "w"), indent=1)
print("F1 COMPLETE", SAVED)
