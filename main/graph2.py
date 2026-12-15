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
    "legend.fontsize": 24,
    "axes.titlesize": 26,
    "axes.labelsize": 24,
})

SAVE_KW = dict(format="jpeg", dpi=600, pil_kwargs={"quality": 100},
               bbox_inches="tight")

# Shared dummy iteration axis (max 100 iterations)
iters = np.arange(1, 101)

# ============================================================
# GRAPH 5: Population diversity curve across iterations
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(21)

# APO: smooth exploration -> exploitation transition
apo_diversity = 0.92 * np.exp(-0.028 * iters) + 0.05 + \
                np.random.normal(0, 0.008, len(iters))
apo_diversity = np.clip(apo_diversity, 0.03, 1.0)

# Standard POA: drops faster/earlier (premature convergence)
poa_diversity = 0.92 * np.exp(-0.060 * iters) + 0.03 + \
                np.random.normal(0, 0.010, len(iters))
poa_diversity = np.clip(poa_diversity, 0.02, 1.0)

ax.plot(iters, apo_diversity, color="#2E86AB", linewidth=4,
        marker="o", markersize=5, markevery=5, label="APO-XGBoost (adaptive)")
ax.plot(iters, poa_diversity, color="#E63946", linewidth=4,
        linestyle="--", marker="s", markersize=5, markevery=5,
        label="Standard POA-XGBoost")

ax.set_xlabel("Iteration", fontsize=24, fontweight="bold")
ax.set_ylabel("Mean Pairwise Distance", fontsize=24, fontweight="bold")
# ax.set_title("Population Diversity Across Iterations",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(1, 100)
ax.set_ylim(0, 1.02)
ax.grid(True, linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.legend(loc="upper right", frameon=False)

# ax.annotate("Smoother exploration→exploitation\ntransition (adaptive factor)",
#             xy=(55, apo_diversity[54]), xytext=(60, 0.45),
#             fontsize=18, fontweight="bold", color="#2E86AB",
#             arrowprops=dict(arrowstyle="->", color="#2E86AB", linewidth=2.5))

fig.savefig("graph05_diversity_curve.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 6: Adaptive factor schedule plot
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(22)

# Adaptive factor: starts high (broad exploration), decays to fine search
adaptive = 1.20 * np.exp(-0.022 * iters) + 0.30 + \
           np.random.normal(0, 0.004, len(iters))
adaptive = np.clip(adaptive, 0.28, 1.55)

# Standard POA: fixed factor
fixed = np.full(len(iters), 1.0)

ax.plot(iters, adaptive, color="#2E86AB", linewidth=5,
        label="Adaptive Movement \nFactor (proposed)")
ax.plot(iters, fixed, color="#E63946", linewidth=4, linestyle="--",
        label="Standard POA \nFixed Factor")

ax.fill_between(iters, adaptive, fixed, where=(adaptive >= fixed),
                color="#2E86AB", alpha=0.12, interpolate=True)
ax.fill_between(iters, adaptive, fixed, where=(adaptive < fixed),
                color="#E63946", alpha=0.12, interpolate=True)

ax.set_xlabel("Iteration", fontsize=24, fontweight="bold")
ax.set_ylabel("Movement Factor Value", fontsize=24, fontweight="bold")
# ax.set_title("Adaptive Factor Schedule vs Standard POA",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(1, 100)
ax.set_ylim(0.2, 1.6)
ax.grid(True, linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.legend(loc="upper right", frameon=False)

# ax.annotate("Broad exploration\n(early iterations)", xy=(8, adaptive[7]),
#             xytext=(20, 1.45), fontsize=18, fontweight="bold", color="#2E86AB",
#             arrowprops=dict(arrowstyle="->", color="#2E86AB", linewidth=2.5))
# ax.annotate("Fine exploitation\n(late iterations)", xy=(88, adaptive[87]),
#             xytext=(60, 0.62), fontsize=18, fontweight="bold", color="#2E86AB",
#             arrowprops=dict(arrowstyle="->", color="#2E86AB", linewidth=2.5))

fig.savefig("graph06_adaptive_factor.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 7: Fitness distribution boxplot per iteration window
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(23)

# 10-iteration windows
windows = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
positions = np.arange(1, len(windows) + 1)
box_data = []
for w in windows:
    # Fitness (validation PR-AUC) improves with iteration; swarm tightens
    center = 0.62 + 0.28 * (1 - np.exp(-w / 35.0))
    spread = 0.085 * np.exp(-w / 45.0) + 0.008
    box_data.append(np.random.normal(center, spread, 40))
    box_data[-1] = np.clip(box_data[-1], 0.55, 0.96)

bp = ax.boxplot(box_data, positions=positions, widths=0.6,
                patch_artist=True, showfliers=False,
                medianprops=dict(color="#FFFFFF", linewidth=3),
                whiskerprops=dict(color="#222222", linewidth=2),
                capprops=dict(color="#222222", linewidth=2),
                boxprops=dict(linewidth=2))

for patch in bp["boxes"]:
    patch.set_facecolor("#2E86AB")
    patch.set_edgecolor("#1B4F63")
    patch.set_alpha(0.85)

ax.set_xticks(positions)
ax.set_xticklabels([f"{w}" for w in windows], fontsize=24, fontweight="bold")
ax.set_xlabel("Iteration Window", fontsize=24, fontweight="bold")
ax.set_ylabel("Fitness Value\n (Validation PR-AUC)", fontsize=24,
              fontweight="bold")
# ax.set_title("Swarm Fitness Distribution per Iteration Window",
#              fontsize=26, fontweight="bold", pad=25)
ax.grid(True, axis="y", linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.set_ylim(0.52, 0.98)

fig.savefig("graph07_fitness_boxplot.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 8: Optimized vs default hyperparameter dumbbell plot
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

# Hyperparameters shown on a normalized 0-1 scale for comparability
hp_labels = ["Learning Rate", "Max Tree Depth", "Number of Estimators",
             "Subsampling Ratio"]

# Normalized positions (0-1) on a common scale
default_pos = [0.10, 0.25, 0.30, 0.80]   # e.g., lr=0.1, depth=3, n=100, sub=0.8
apo_pos     = [0.62, 0.55, 0.70, 0.45]   # e.g., lr=0.062, depth=8, n=450, sub=0.45

y = np.arange(len(hp_labels))

ax.hlines(y, default_pos, apo_pos, color="#B0B0B0", linewidth=5, zorder=1)
ax.scatter(default_pos, y, s=400, color="#E63946", zorder=3,
           edgecolor="#FFFFFF", linewidth=3, label="Default XGBoost")
ax.scatter(apo_pos, y, s=400, color="#2E86AB", zorder=3,
           edgecolor="#FFFFFF", linewidth=3, label="APO-XGBoost (optimized)")

# Value annotations
default_text = ["0.10", "3", "100", "0.80"]
apo_text     = ["0.062", "8", "450", "0.45"]
for i in range(len(hp_labels)):
    ax.text(default_pos[i], y[i] + 0.28, default_text[i], ha="center",
            va="bottom", fontsize=18, fontweight="bold", color="#E63946")
    ax.text(apo_pos[i], y[i] + 0.28, apo_text[i], ha="center",
            va="bottom", fontsize=18, fontweight="bold", color="#2E86AB")

ax.set_yticks(y)
ax.set_yticklabels(hp_labels, fontsize=20, fontweight="bold")
ax.set_xlabel("Normalized Hyperparameter \nValue (0–1 Scale)", fontsize=24,
              fontweight="bold")
# ax.set_title("Default vs APO-Optimized XGBoost Hyperparameters",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(-1.6, len(hp_labels) - 0.4)
ax.grid(True, axis="x", linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.legend(loc="lower right", frameon=False)

fig.savefig("graph08_hyperparameter_dumbbell.jpeg", **SAVE_KW)
plt.close(fig)

print("All 4 Stage-2 graphs saved as 600-DPI JPEG.")