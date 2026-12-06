"""Generates comparison figures from experiment CSV logs."""

import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate"
os.makedirs(OUT_DIR, exist_ok=True)

zp = "user_uploaded_files/ttl=63d/user_uploaded/drive-download-20261129T042329Z-1-001.zip"
dfs = []
with zipfile.ZipFile(zp) as z:
    for name in sorted(z.namelist()):
        if name.endswith(".csv"):
            with z.open(name) as f:
                dfs.append(pd.read_csv(f))

for fn in ["runs_IndoNLU_normalize_first.csv", "runs_IndoNLU_cross_event.csv"]:
    dfs.append(pd.read_csv(f"user_uploaded_files/ttl=63d/user_uploaded/{fn}"))

df = pd.concat(dfs, ignore_index=True)
df["Condition"] = df["Train"].fillna(df.get("Condition", "")).astype(str)
# Standardize condition names
def map_cond(r):
    t = str(r.get("Train", ""))
    c = str(r.get("Condition", ""))
    if "normalize_first" in c or "Normalize_First" in c:
        return "Normalize First + Tag"
    if "Cross_Event" in c:
        return "Cross-Event (Non-Fire)"
    if "ablation_colloquial" in t:
        return "Ablation: Colloquial"
    if "ablation_slips" in t:
        return "Ablation: Slips"
    if "entity_specific" in t:
        return "Entity-Specific (Ours)"
    if "pooled_empirical" in t:
        return "Pooled Empirical"
    if "uniform_typo" in t:
        return "Uniform Typo"
    if "mention_replacement" in t:
        return "Mention Replacement"
    if t.endswith("train.csv"):
        return "No Augmentation"
    return c

df["Cond"] = df.apply(map_cond, axis=1)
df3 = df[df["Seed"].isin([42, 123, 456])].copy()

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

# ── FIGURE 1: IndoNLU Method Comparison across Clean, Noisy_400, Stress_20 ──
methods = ["No Augmentation", "Normalize First + Tag", "Mention Replacement", "Uniform Typo", "Pooled Empirical", "Entity-Specific (Ours)"]
sub1 = df3[df3["Model"] == "IndoNLU"]

fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=200)
x = np.arange(len(methods))
w = 0.25

# Map Normalize First test names to Stress_20 and Noisy_400
def get_stats(cond, ts):
    if cond == "Normalize First + Tag":
        ts_map = {"Noisy_400": "Noisy_400_Normalized", "Stress_20": "Stress_20_Normalized", "Clean": "Clean"}
        if ts == "Clean":
            # Clean text isn't modified by normalization -> same as No Augmentation Clean
            s = sub1[(sub1["Cond"] == "No Augmentation") & (sub1["TestSet"] == "Clean")]["Macro_F1"]
        else:
            s = sub1[(sub1["Cond"] == cond) & (sub1["TestSet"] == ts_map[ts])]["Macro_F1"]
    else:
        s = sub1[(sub1["Cond"] == cond) & (sub1["TestSet"] == ts)]["Macro_F1"]
    return s.mean(), s.std()

colors = ["#1F4E79", "#2E8B57", "#D97706"]
for idx_ts, (ts, label) in enumerate([("Clean", "Clean Test (414)"), ("Stress_20", "NERQual Stress 20%"), ("Noisy_400", "Naturally Noisy (400)")]):
    means = [get_stats(m, ts)[0] for m in methods]
    stds = [get_stats(m, ts)[1] for m in methods]
    bars = ax.bar(x + (idx_ts - 1) * w, means, w, yerr=stds, capsize=3, label=label, color=colors[idx_ts], alpha=0.92)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width()/2, m + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax.set_ylabel("Macro F1-Score (%)")
ax.set_title("IndoNLU Macro F1-Score Comparison Across Augmentation Conditions (Mean ± SD, 3 Seeds)", fontweight="bold", pad=10)
ax.set_xticks(x)
ax.set_xticklabels(["No Aug.", "Normalize\nFirst + Tag", "Mention\nRepl.", "Uniform\nTypo", "Pooled\nEmpirical", "Entity-Specific\n(Ours)"])
ax.set_ylim(50, 96)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(frameon=True, loc="upper right", ncol=3, fontsize=8.5)
plt.tight_layout()
fig1_path = os.path.join(OUT_DIR, "fig1_method_comparison.png")
plt.savefig(fig1_path, dpi=200)
plt.close()

# ── FIGURE 2: Two-panel (Cross-Backbone Noisy/Stress20 + Ablation Per-Entity EVE/LOC/ORG on Stress20) ──
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=200)

# Left panel: Cross-backbone on Noisy_400 and Stress_20
models = ["IndoNLU", "IndoLEM", "IndoBERTweet", "CANINE"]
xm = np.arange(len(models))
bw = 0.20

for i, (cond, ts, lbl, col) in enumerate([
    ("No Augmentation", "Noisy_400", "No Aug (Noisy 400)", "#94A3B8"),
    ("Entity-Specific (Ours)", "Noisy_400", "Entity-Specific (Noisy 400)", "#2E8B57"),
    ("No Augmentation", "Stress_20", "No Aug (Stress 20%)", "#475569"),
    ("Entity-Specific (Ours)", "Stress_20", "Entity-Specific (Stress 20%)", "#1F4E79"),
]):
    vals = [df3[(df3["Model"]==m) & (df3["Cond"]==cond) & (df3["TestSet"]==ts)]["Macro_F1"].mean() for m in models]
    errs = [df3[(df3["Model"]==m) & (df3["Cond"]==cond) & (df3["TestSet"]==ts)]["Macro_F1"].std() for m in models]
    ax1.bar(xm + (i - 1.5)*bw, vals, bw, yerr=errs, capsize=2, label=lbl, color=col)

ax1.set_title("(a) Cross-Backbone Robustness", fontweight="bold", fontsize=10)
ax1.set_ylabel("Macro F1-Score (%)")
ax1.set_xticks(xm)
ax1.set_xticklabels(models)
ax1.set_ylim(50, 88)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.legend(fontsize=7.5, loc="lower right")

# Right panel: Per-Entity F1 (EVE, LOC, ORG) on Stress_20 for IndoNLU Ablations
abl_conds = ["No Augmentation", "Pooled Empirical", "Entity-Specific (Ours)", "Ablation: Slips", "Ablation: Colloquial"]
abl_lbls = ["No Aug", "Pooled", "Entity-Spec", "Slips Only", "Colloquial"]
xa = np.arange(len(abl_conds))
ew = 0.24
for i, (ent_col, elbl, ecol) in enumerate([("EVE_F1", "EVE", "#0EA5E9"), ("LOC_F1", "LOC", "#F59E0B"), ("ORG_F1", "ORG", "#EF4444")]):
    vals = [sub1[(sub1["Cond"]==c) & (sub1["TestSet"]=="Stress_20")][ent_col].mean() for c in abl_conds]
    errs = [sub1[(sub1["Cond"]==c) & (sub1["TestSet"]=="Stress_20")][ent_col].std() for c in abl_conds]
    ax2.bar(xa + (i - 1)*ew, vals, ew, yerr=errs, capsize=2, label=elbl, color=ecol)

ax2.set_title("(b) Per-Entity F1 & Ablation on Stress 20% (IndoNLU)", fontweight="bold", fontsize=10)
ax2.set_ylabel("Entity F1-Score (%)")
ax2.set_xticks(xa)
ax2.set_xticklabels(abl_lbls, fontsize=8.5)
ax2.set_ylim(35, 92)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.legend(fontsize=8, loc="upper right", ncol=3)

plt.tight_layout()
fig2_path = os.path.join(OUT_DIR, "fig2_cross_backbone_ablation.png")
plt.savefig(fig2_path, dpi=200)
plt.close()

print("Saved charts:", fig1_path, fig2_path)
