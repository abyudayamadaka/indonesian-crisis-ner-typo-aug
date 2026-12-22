import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = "artifacts/file_generation/ttl=63d/output/figures_v4"
os.makedirs(OUT_DIR, exist_ok=True)

# Clean IEEE publication defaults (Okabe-Ito colorblind-safe palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

OI_BLUE   = "#0072B2"
OI_ORANGE = "#D55E00"
OI_GREEN  = "#009E73"
OI_SKY    = "#56B4E9"
OI_AMBER  = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_GRAY   = "#555555"
BG_BOX    = "#F4F7FA"
BORDER_B  = "#1F4E79"
BORDER_T  = "#2E6F40"
BG_BOX_T  = "#F2F8F4"
BORDER_A  = "#8C4A00"
BG_BOX_A  = "#FDF6EE"

# ==============================================================================
# FIG 1: Simplified Pipeline Diagram (3-6 words/box, no black fill, no ". .")
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def draw_box(x, y, w, h, title, sub, fc, ec, title_color="#111111"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.2
        )
        ax.add_patch(box)
        ax.text(x + w/2, y + h*0.64, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=title_color)
        if sub:
            ax.text(x + w/2, y + h*0.30, sub, ha="center", va="center",
                    fontsize=7.0, color="#333333")

    def arrow(x1, y1, x2, y2):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3",
            color="#444444", linewidth=1.1, mutation_scale=1.0
        )
        ax.add_patch(arr)

    # Row 1: Data & Mining
    draw_box(0.15, 2.15, 2.05, 1.05, "1. Crisis Tweet Data", "Raw pool + labeled SRL", BG_BOX, BORDER_B)
    draw_box(2.70, 2.15, 2.05, 1.05, "2. Deduplication", "Exact & Jaccard checks", BG_BOX, BORDER_B)
    draw_box(5.25, 2.15, 2.05, 1.05, "3. Filtered Mining", "Lexicon & context cues", BG_BOX, BORDER_B)
    draw_box(7.80, 2.15, 2.05, 1.05, "4. Human Audit", "2 annotators (consensus)", BG_BOX_A, BORDER_A)

    arrow(2.25, 2.67, 2.65, 2.67)
    arrow(4.80, 2.67, 5.20, 2.67)
    arrow(7.35, 2.67, 7.75, 2.67)


    # Row 2: Augmentation, Training & Evaluation (right-to-left? No, keep clear left-to-right!)
    # Draw clean orthogonal line from box 4 bottom to box 5 left
    ax.plot([8.82, 8.82, 1.18, 1.18], [2.10, 1.72, 1.72, 1.48], color="#444444", linewidth=1.1)
    arrow(1.18, 1.55, 1.18, 1.40)

    draw_box(0.15, 0.30, 2.05, 1.05, "5. Noise Modeling", "Validated P(o|c) & stats", BG_BOX_A, BORDER_A)
    draw_box(2.70, 0.30, 2.05, 1.05, "6. Augmentation", "Entity-specific vs controls", BG_BOX_T, BORDER_T)
    draw_box(5.25, 0.30, 2.05, 1.05, "7. Model Training", "Subword, CANINE, GLiNER", BG_BOX_T, BORDER_T)
    draw_box(7.80, 0.30, 2.05, 1.05, "8. Evaluation", "Bootstrap, Holm & errors", BG_BOX_T, BORDER_T)

    arrow(2.25, 0.82, 2.65, 0.82)
    arrow(4.80, 0.82, 5.20, 0.82)
    arrow(7.35, 0.82, 7.75, 0.82)

    # Clean legend strip at top
    leg = [
        mpatches.Patch(facecolor=BG_BOX, edgecolor=BORDER_B, label="Data & mining"),
        mpatches.Patch(facecolor=BG_BOX_A, edgecolor=BORDER_A, label="Validation & estimation"),
        mpatches.Patch(facecolor=BG_BOX_T, edgecolor=BORDER_T, label="Training & evaluation"),
    ]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 1.04),
              ncol=3, frameon=False, fontsize=7.5)

    plt.tight_layout(pad=0.3)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{OUT_DIR}/fig1_pipeline_v4.{ext}", bbox_inches="tight")
    plt.close(fig)

# ==============================================================================
# FIG 2: Step-Matched Forest Diff Plot (95% Bootstrap CI) + Strong Norm-First
# ==============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Forest plot of paired bootstrap diffs on Noisy_400 (5 seeds, B=10,000)
    labels = [
        "ES (k=2) − NoAug\n(15 ep, step-matched)",
        "ES (k=2) − NoAug\n(5 ep baseline)",
        "NoAug (15 ep) − NoAug\n(5 ep, step control)",
    ]
    means = np.array([-1.56, -1.47, 0.09])
    lo    = np.array([-3.11, -3.28, -0.97])
    hi    = np.array([ 0.07,  0.42,  1.27])
    y     = np.arange(len(labels))
    colors = [OI_ORANGE, OI_AMBER, OI_BLUE]

    ax1.axvline(0, color=OI_GRAY, linestyle="--", linewidth=1.0, zorder=1)
    for i in range(len(labels)):
        ax1.errorbar(means[i], y[i], xerr=[[means[i]-lo[i]], [hi[i]-means[i]]],
                     fmt="o", color=colors[i], ecolor=colors[i],
                     markersize=6.5, elinewidth=1.8, capsize=4, zorder=3)
        p_txt = ["p = 0.062", "p = 0.133", "p = 0.844"][i]
        ax1.text(hi[i] + 0.18, y[i], f"{means[i]:+.2f}\n({p_txt})",
                 va="center", ha="left", fontsize=7.2, color="#222222")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.8)
    ax1.set_xlim(-3.9, 3.2)
    ax1.set_ylim(-0.55, 2.50)
    ax1.set_xlabel("Δ Macro-F1 on Noisy_400 (pp, 95% CI)")
    ax1.text(-0.02, 1.04, "(a) Step-matched & bootstrap diffs", transform=ax1.transAxes,
             fontsize=8.8, fontweight="bold", ha="left")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel B: Strong Normalize-First baselines on Noisy_400 (3 seeds, Mean ± SD)
    x = np.arange(3)
    w = 0.34
    noaug_m = [56.36, 56.57, 56.34]
    noaug_s = [1.24,  1.01,  1.21]
    es_m    = [53.99, 53.45, 54.29]
    es_s    = [0.50,  0.84,  0.40]

    b1 = ax2.bar(x - w/2, noaug_m, w, yerr=noaug_s, capsize=3,
                 color=OI_BLUE, label="NoAug (5 ep)", edgecolor="white", linewidth=0.6)
    b2 = ax2.bar(x + w/2, es_m, w, yerr=es_s, capsize=3,
                 color=OI_ORANGE, hatch="//", label="ES (k=2)", edgecolor="white", linewidth=0.6)

    for rect, val in zip(b1, noaug_m):
        ax2.text(rect.get_x() + rect.get_width()/2, val + 1.45, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=6.7, color=OI_BLUE, fontweight="bold")
    for rect, val in zip(b2, es_m):
        ax2.text(rect.get_x() + rect.get_width()/2, val + 1.15, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=6.7, color=OI_ORANGE, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Raw\nNoisy_400", "Salsabila\n(2018)", "KBBI\nEdit-1"], fontsize=8)
    ax2.set_ylim(50, 60.5)
    ax2.set_ylabel("Macro-F1 on Noisy_400 (%)")
    ax2.text(-0.02, 1.04, "(b) Normalize-first baselines (Mean ± SD)", transform=ax2.transAxes,
             fontsize=8.8, fontweight="bold", ha="left")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout(w_pad=2.0)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{OUT_DIR}/fig2_diff_and_normfirst_v4.{ext}", bbox_inches="tight")
    plt.close(fig)

# ==============================================================================
# FIG 3: CANINE LR Tuning (18/18 runs) + Validated-Only P(o|c) (N=115)
# ==============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.0, 1.2]})

    # Panel A: CANINE LR tuning on Noisy_400 (3 seeds, Mean ± SD)
    x = np.arange(3)
    w = 0.34
    no_m = [51.36, 50.54, 43.23]
    no_s = [3.06,  0.43,  3.79]
    es_m = [50.55, 51.10, 49.06]
    es_s = [0.28,  0.62,  1.37]

    ax1.bar(x - w/2, no_m, w, yerr=no_s, capsize=3,
            color=OI_BLUE, label="NoAug", edgecolor="white", linewidth=0.6)
    ax1.bar(x + w/2, es_m, w, yerr=es_s, capsize=3,
            color=OI_ORANGE, hatch="//", label="ES (k=2)", edgecolor="white", linewidth=0.6)

    for i in range(3):
        ax1.text(x[i] - w/2, no_m[i] + no_s[i] + 0.5, f"{no_m[i]:.1f}",
                 ha="center", va="bottom", fontsize=6.6, color=OI_BLUE, fontweight="bold")
        ax1.text(x[i] + w/2, es_m[i] + es_s[i] + 0.5, f"{es_m[i]:.1f}",
                 ha="center", va="bottom", fontsize=6.6, color=OI_ORANGE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(["5e-5", "1e-4", "2e-4"], fontsize=8.5)
    ax1.set_xlabel("CANINE-c Learning Rate")
    ax1.set_ylim(36, 61)
    ax1.set_ylabel("Macro-F1 on Noisy_400 (%)")
    ax1.text(-0.02, 1.04, "(a) CANINE-c LR tuning (n = 3 seeds)", transform=ax1.transAxes,
             fontsize=8.8, fontweight="bold", ha="left")
    ax1.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Validated-only P(o|c) (N=115, consensus kappa = 0.873, p_MC = 0.502)
    cats = ["Deletion", "Insertion", "QWERTY\nSub", "Other\nSub", "Transpos.", "Elong."]
    eve  = [40.5, 21.6, 18.9, 16.2, 0.0, 2.7]
    loc  = [47.1, 17.6, 14.7, 17.6, 0.0, 2.9]
    org  = [43.2, 18.2, 22.7,  4.5, 6.8, 4.5]

    x2 = np.arange(len(cats))
    bw = 0.26
    ax2.bar(x2 - bw, eve, bw, color=OI_BLUE, label="EVE (n=37)")
    ax2.bar(x2,      loc, bw, color=OI_ORANGE, hatch="//", label="LOC (n=34)")
    ax2.bar(x2 + bw, org, bw, color=OI_GREEN, hatch="..", label="ORG (n=44)")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=6.9)
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("Validated Share (%)")
    ax2.text(-0.02, 1.04, "(b) Validated P(o|c) (N = 115, p_MC = 0.502)", transform=ax2.transAxes,
             fontsize=8.8, fontweight="bold", ha="left")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.3)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout(w_pad=2.0)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{OUT_DIR}/fig3_canine_and_poc_v4.{ext}", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all V4 vector figures in:", OUT_DIR)
    for f in sorted(os.listdir(OUT_DIR)):
        print(" -", f)
