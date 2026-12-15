import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ============================================================
# GLOBAL STYLE: Times New Roman, bold, size 24
# ============================================================
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.weight": "bold",
    "font.size": 24,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 18,
    "axes.titlesize": 26,
    "axes.labelsize": 24,
})

SAVE_KW = dict(format="jpeg", dpi=600, pil_kwargs={"quality": 100},
               bbox_inches="tight")

# Shared feature ordering (top 10 by |SHAP|)
features = [
    "int_rate", "fico_range_low", "dti", "term",
    "revol_util", "annual_inc", "grade", "sub_grade",
    "inq_last_6mths", "open_acc"
]

# ============================================================
# GRAPH 17: Multi-case waterfall comparison panel (3 borrowers)
# ============================================================
# NOTE: This is ONE figure containing three waterfall panels side-by-side
# (the "comparison panel" is the deliverable), but we draw them as a
# single custom figure rather than default matplotlib subplots.

fig = plt.figure(figsize=(24, 12))

# Three borrowers: high-risk TP, low-risk TN, misclassified FN
cases = [
    {"title": "High-Risk True Positive\n(Pred = 0.87, True = Default)",
     "base": 0.20,
     "shap": [0.18, 0.14, 0.10, 0.08, 0.07, 0.04, 0.03, 0.02, 0.01, 0.00]},
    {"title": "Low-Risk True Negative\n(Pred = 0.09, True = Non-Default)",
     "base": 0.20,
     "shap": [-0.16, -0.12, -0.09, -0.06, -0.05, -0.03, -0.02, -0.01, -0.01, 0.00]},
    {"title": "Misclassified Case\n(Pred = 0.61, True = Non-Default)",
     "base": 0.20,
     "shap": [0.12, 0.09, 0.07, 0.05, 0.04, 0.02, 0.01, 0.01, 0.00, -0.01]},
]

panel_w = 0.30
gap = 0.02
x_starts = [0.03, 0.03 + panel_w + gap, 0.03 + 2 * (panel_w + gap)]

for idx, case in enumerate(cases):
    ax = fig.add_axes([x_starts[idx], 0.12, panel_w, 0.72])

    base = case["base"]
    shap_vals = np.array(case["shap"])
    cum = base + np.cumsum(shap_vals)
    starts = np.concatenate([[base], cum[:-1]])

    y_pos = np.arange(len(features))[::-1]  # top feature at top

    for i in range(len(features)):
        val = shap_vals[i]
        color = "#E63946" if val >= 0 else "#2E86AB"
        left = min(starts[i], starts[i] + val)
        width = abs(val)
        ax.barh(y_pos[i], width, left=left, height=0.65,
                color=color, edgecolor="#FFFFFF", linewidth=1.5)

    # Final prediction line
    ax.axvline(cum[-1], color="#222222", linestyle="--", linewidth=3)
    ax.text(cum[-1] + 0.01, len(features) - 0.5,
            f"Pred = {cum[-1]:.2f}", fontsize=16, fontweight="bold",
            color="#222222", va="top")

    # Base value line
    ax.axvline(base, color="#6D6875", linestyle=":", linewidth=2.5)
    ax.text(base - 0.01, -0.9, f"Base = {base:.2f}", fontsize=14,
            fontweight="bold", color="#6D6875", ha="right")

    ax.set_yticks(y_pos)
    if idx == 0:
        ax.set_yticklabels(features, fontsize=15, fontweight="bold")
    else:
        ax.set_yticklabels([])

    ax.set_xlim(0, 1.0)
    ax.set_ylim(-1.2, len(features) - 0.3)
    ax.set_xlabel("Predicted Probability", fontsize=18, fontweight="bold")
    ax.set_title(case["title"], fontsize=18, fontweight="bold", pad=12)
    ax.grid(True, axis="x", linestyle=":", color="#CCCCCC", linewidth=1.0)

# Shared legend
red_patch = mpatches.Patch(color="#E63946", label="Pushes → Default")
blue_patch = mpatches.Patch(color="#2E86AB", label="Pushes → Non-Default")
fig.legend(handles=[red_patch, blue_patch], loc="upper center",
           ncol=2, frameon=False, fontsize=20, bbox_to_anchor=(0.5, 0.99))

fig.suptitle("Multi-Case TreeSHAP Waterfall Comparison Panel",
             fontsize=28, fontweight="bold", y=0.98)

# fig.savefig("graph17_waterfall_comparison.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 18: Local explanation trajectory plot (one borrower)
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

# One borrower: features added in order of |SHAP| (largest first)
base = 0.20
shap_vals = np.array([0.16, 0.12, 0.09, 0.07, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01])
order = np.argsort(-np.abs(shap_vals))
ordered_feats = [features[i] for i in order]
ordered_shap = shap_vals[order]

cum_prob = base + np.cumsum(ordered_shap)
x = np.arange(1, len(ordered_feats) + 1)

# Trajectory line
ax.plot(x, cum_prob, color="#2E86AB", linewidth=5,
        marker="*", markersize=34, markerfacecolor="#2E86AB",
        markeredgecolor="#FFFFFF", markeredgewidth=3,
        label="Cumulative Predicted Probability")

# Base line
ax.axhline(base, color="#6D6875", linestyle=":", linewidth=3,
           label=f"Base Value = {base:.2f}")

# Shade regions
ax.fill_between(x, base, cum_prob, where=(cum_prob >= base),
                color="#E63946", alpha=0.18, interpolate=True,
                label="Pushes → Default")
ax.fill_between(x, base, cum_prob, where=(cum_prob < base),
                color="#2E86AB", alpha=0.18, interpolate=True)

# Annotate each step with feature name + SHAP value
# for i in range(len(x)):
#     val = ordered_shap[i]
#     color = "#E63946" if val >= 0 else "#2E86AB"
#     offset = 0.025 if val >= 0 else -0.045
#     ax.text(x[i], cum_prob[i] + offset,
#             f"{ordered_feats[i]}\n({val:+.2f})",
#             ha="center", va="bottom" if val >= 0 else "top",
#             fontsize=9, fontweight="bold", color=color)

# Final prediction marker
# ax.scatter([x[-1]], [cum_prob[-1]], s=500, color="#222222",
#            edgecolor="#FFFFFF", linewidth=3, zorder=6)
# ax.text(x[-1] + 0.15, cum_prob[-1],
#         f"Final\nPred = {cum_prob[-1]:.2f}",
#         fontsize=10, fontweight="bold", color="#222222", va="center",
#         bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFFFF",
#                   edgecolor="#222222", linewidth=2.5))

ax.set_xlabel("Features Added (Ordered by |SHAP|)", fontsize=24,
              fontweight="bold")
ax.set_ylabel("Predicted Default Probability", fontsize=24,
              fontweight="bold")
# ax.set_title("Local Explanation Trajectory (Single Borrower)",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(0.5, len(x) + 0.9)
ax.set_ylim(-0.3, 1.0)
ax.set_xticks(x)
ax.set_xticklabels([f"Step {i}" for i in x], fontsize=18, fontweight="bold",rotation=20)
ax.grid(True, linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.legend(loc="lower right", frameon=False)

fig.savefig("graph18_trajectory.jpeg", **SAVE_KW)
plt.close(fig)

print("Stage-5 graphs saved as 600-DPI JPEG.")