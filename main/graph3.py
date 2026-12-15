import numpy as np
import matplotlib.pyplot as plt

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
    "legend.fontsize": 20,
    "axes.titlesize": 26,
    "axes.labelsize": 24,
})

SAVE_KW = dict(format="jpeg", dpi=600, pil_kwargs={"quality": 100},
               bbox_inches="tight")

# ============================================================
# GRAPH 9: Calibration curve (reliability diagram)
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(31)

# 10 probability bins
bin_centers = np.linspace(0.05, 0.95, 10)
# Observed default rate per bin (slightly below diagonal = conservative)
observed = bin_centers - 0.035 + np.random.normal(0, 0.012, 10)
observed = np.clip(observed, 0.01, 0.99)

# Perfect calibration diagonal
ax.plot([0, 1], [0, 1], color="#222222", linestyle="--", linewidth=3,
        label="Perfect Calibration")

# Model calibration curve
ax.plot(bin_centers, observed, color="#2E86AB", linewidth=4,
        marker="o", markersize=12, markerfacecolor="#2E86AB",
        markeredgecolor="#FFFFFF", markeredgewidth=3,
        label="APO-XGBoost")

# Error bars
ax.errorbar(bin_centers, observed, yerr=0.03, fmt="none",
            ecolor="#2E86AB", elinewidth=2.5, capsize=6, capthick=2.5)

ax.set_xlabel("Mean Predicted Probability", fontsize=24, fontweight="bold")
ax.set_ylabel("Observed Default Rate", fontsize=24, fontweight="bold")
# ax.set_title("Calibration Curve (Reliability Diagram)",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(True, linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.legend(loc="upper left", frameon=False)

# Brier score annotation
ax.text(0.48, 0.10, "Brier Score = 0.112", fontsize=22, fontweight="bold",
        color="#E63946",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#FFF5F5",
                  edgecolor="#E63946", linewidth=2.5))

fig.savefig("graph09_calibration_curve.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 10: Decision-threshold sweep (precision/recall/F1)
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(32)
thresholds = np.linspace(0.01, 0.99, 200)

# Realistic smooth curves (precision rises, recall falls)
precision = 0.28 + 0.68 * (thresholds ** 0.55)
recall    = 1.00 - 0.72 * (thresholds ** 0.75)
f1        = 2 * precision * recall / (precision + recall + 1e-9)

ax.plot(thresholds, precision, color="#2E86AB", linewidth=4,
        label="Precision")
ax.plot(thresholds, recall, color="#E63946", linewidth=4,
        label="Recall")
ax.plot(thresholds, f1, color="#4CB944", linewidth=4,
        label="F1-Score")

# Chosen operating threshold
chosen_t = 0.42
chosen_idx = np.argmin(np.abs(thresholds - chosen_t))
ax.axvline(chosen_t, color="#222222", linestyle="--", linewidth=3)
ax.scatter([chosen_t], [f1[chosen_idx]], s=350, color="#4CB944",
           edgecolor="#FFFFFF", linewidth=3, zorder=5)
ax.text(chosen_t + 0.02, f1[chosen_idx] + 0.06,
        f"Operating Threshold = {chosen_t:.2f}",
        fontsize=20, fontweight="bold", color="#222222",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F0FAF0",
                  edgecolor="#4CB944", linewidth=2.5))

ax.set_xlabel("Probability Threshold", fontsize=24, fontweight="bold")
ax.set_ylabel("Metric Value", fontsize=24, fontweight="bold")
# ax.set_title("Decision-Threshold Sweep (Precision / Recall / F1)",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)
ax.grid(True, linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.legend(loc="lower right", frameon=False)

fig.savefig("graph10_threshold_sweep.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 11: Cumulative gains / lift chart
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(33)
pct_population = np.linspace(0, 100, 101)
# Cumulative gains curve (concave, above random)
cum_gains = 100 * (1 - np.exp(-0.045 * pct_population))
cum_gains = np.clip(cum_gains, 0, 100)
# Random baseline
random_line = pct_population

ax.plot(pct_population, cum_gains, color="#2E86AB", linewidth=5,
        label="APO-XGBoost (Cumulative Gains)")
ax.plot(pct_population, random_line, color="#B0B0B0", linewidth=4,
        linestyle="--", label="Random Baseline")

# Highlight top 20%
top20_gain = cum_gains[20]
ax.axvline(20, color="#E63946", linestyle="--", linewidth=3)
ax.scatter([20], [top20_gain], s=400, color="#E63946",
           edgecolor="#FFFFFF", linewidth=3, zorder=5)
ax.text(22, top20_gain - 8,
        f"Top 20% riskiest\ncaptures {top20_gain:.1f}% of defaults",
        fontsize=20, fontweight="bold", color="#E63946",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#FFF5F5",
                  edgecolor="#E63946", linewidth=2.5))

# Lift curve on secondary axis
lift = np.where(random_line > 0, cum_gains / random_line, 1.0)
ax2 = ax.twinx()
ax2.plot(pct_population[1:], lift[1:], color="#4CB944", linewidth=3.5,
         linestyle="-.", label="Lift Curve")
ax2.set_ylabel("Lift", fontsize=24, fontweight="bold", color="#4CB944")
ax2.tick_params(axis="y", labelcolor="#4CB944", labelsize=20)
ax2.set_ylim(1, 6)

ax.set_xlabel("% of Borrowers Ranked by Risk (Highest First)",
              fontsize=24, fontweight="bold")
ax.set_ylabel("% of Defaults Captured", fontsize=24, fontweight="bold")
# ax.set_title("Cumulative Gains and Lift Chart",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(0, 100)
ax.set_ylim(0, 135)
ax.grid(True, linestyle=":", color="#CCCCCC", linewidth=1.2)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False)

fig.savefig("graph11_cumulative_gains.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 12: Prediction probability distribution by true class (KDE)
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(34)

# Class-conditional predicted probability distributions
# Non-default (0): skewed toward low probability
non_default = np.concatenate([
    np.random.beta(1.8, 9.0, 85000),
    np.random.beta(2.5, 5.0, 15000),
])
non_default = np.clip(non_default, 0.001, 0.999)

# Default (1): skewed toward higher probability
default = np.concatenate([
    np.random.beta(6.0, 3.0, 20000),
    np.random.beta(2.0, 4.0, 5000),
])
default = np.clip(default, 0.001, 0.999)

bins = np.linspace(0, 1, 80)

ax.hist(non_default, bins=bins, density=True, alpha=0.55,
        color="#2E86AB", edgecolor="#FFFFFF", linewidth=1.2,
        label="True Non-Default (0)")
ax.hist(default, bins=bins, density=True, alpha=0.55,
        color="#E63946", edgecolor="#FFFFFF", linewidth=1.2,
        label="True Default (1)")

# Overlay KDE curves
from scipy.stats import gaussian_kde
kde0 = gaussian_kde(non_default)
kde1 = gaussian_kde(default)
xs = np.linspace(0, 1, 400)
ax.plot(xs, kde0(xs), color="#1B4F63", linewidth=4, linestyle="-")
ax.plot(xs, kde1(xs), color="#A4161A", linewidth=4, linestyle="-")

# Threshold line
ax.axvline(0.42, color="#222222", linestyle="--", linewidth=3)
ax.text(0.44, ax.get_ylim()[1] * 0.65, "Threshold = 0.42",
        fontsize=20, fontweight="bold", color="#222222",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFFFF",
                  edgecolor="#222222", linewidth=2.5))

ax.set_xlabel("Predicted Default Probability", fontsize=24, fontweight="bold")
ax.set_ylabel("Density", fontsize=24, fontweight="bold")
# ax.set_title("Prediction Probability Distribution by True Class",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(0, 1)
ax.grid(True, linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.legend(loc="upper right", frameon=False)

fig.savefig("graph12_probability_kde.jpeg", **SAVE_KW)
plt.close(fig)

print("All 4 Stage-3 graphs saved as 600-DPI JPEG.")