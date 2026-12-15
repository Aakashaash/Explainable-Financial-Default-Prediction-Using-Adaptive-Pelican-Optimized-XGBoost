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

# Shared top-10 feature list
top_features = [
    "int_rate", "fico_range_low", "dti", "term",
    "revol_util", "annual_inc", "grade", "sub_grade",
    "inq_last_6mths", "open_acc"
]

# ============================================================
# GRAPH 13: SHAP interaction matrix heatmap (top-10 features)
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(41)
n = len(top_features)

# Build symmetric interaction matrix
inter = np.random.uniform(0.01, 0.14, (n, n))
inter = (inter + inter.T) / 2
np.fill_diagonal(inter, 0.0)

# Inject known strong interactions
pairs = [(0, 6), (0, 7), (1, 7), (2, 5), (3, 0), (4, 2), (8, 1), (9, 4)]
for i, j in pairs:
    v = np.random.uniform(0.18, 0.28)
    inter[i, j] = v
    inter[j, i] = v

im = ax.imshow(inter, cmap="YlOrRd", vmin=0, vmax=0.28,
               interpolation="nearest")

ax.set_xticks(range(n))
ax.set_xticklabels(top_features, rotation=45, ha="right",
                   fontsize=18, fontweight="bold")
ax.set_yticks(range(n))
ax.set_yticklabels(top_features, fontsize=18, fontweight="bold")
# ax.set_title("SHAP Interaction Matrix (Top-10 Features)",
#              fontsize=26, fontweight="bold", pad=25)

# Annotate cell values
for i in range(n):
    for j in range(n):
        val = inter[i, j]
        color = "#FFFFFF" if val > 0.18 else "#222222"
        if val > 0.005:
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=color)

cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label("Mean |SHAP Interaction Value|", fontsize=22,
               fontweight="bold")
cbar.ax.tick_params(labelsize=24)

fig.savefig("graph13_shap_interaction_matrix.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 14: SHAP value distribution violin plot per feature
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(42)

# Generate realistic SHAP distributions per feature
shap_data = []
scales = [0.085, 0.075, 0.065, 0.060, 0.055, 0.050, 0.045, 0.040, 0.035, 0.030]
centers = [0.02, -0.03, 0.04, -0.05, 0.03, -0.02, 0.06, 0.05, 0.025, -0.015]
for s, c in zip(scales, centers):
    d = np.random.normal(c, s, 2000)
    # Add slight skew
    d = d + np.random.exponential(0.01, 2000) * np.sign(d)
    shap_data.append(d)

parts = ax.violinplot(shap_data, positions=range(len(top_features)),
                      showmeans=True, showmedians=False, showextrema=False,
                      widths=0.8)

for pc in parts["bodies"]:
    pc.set_facecolor("#2E86AB")
    pc.set_edgecolor("#1B4F63")
    pc.set_alpha(0.75)
    pc.set_linewidth(2)

# Add mean markers
means = [np.mean(d) for d in shap_data]
ax.scatter(range(len(top_features)), means, s=120, color="#E63946",
           edgecolor="#FFFFFF", linewidth=2.5, zorder=5, label="Mean SHAP")

ax.axhline(0, color="#222222", linestyle="--", linewidth=2.5)
ax.set_xticks(range(len(top_features)))
ax.set_xticklabels(top_features, rotation=45, ha="right",
                   fontsize=20, fontweight="bold")
ax.set_ylabel("SHAP Value", fontsize=24, fontweight="bold")
# ax.set_title("SHAP Value Distribution per Feature (Violin Plot)",
#              fontsize=26, fontweight="bold", pad=25)
ax.grid(True, axis="y", linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.legend(loc="upper right", frameon=False)

fig.savefig("graph14_shap_violin.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 15: Positive vs negative SHAP contribution stacked bar
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(43)

pos_mass = np.array([0.82, 0.68, 0.55, 0.48, 0.42, 0.35, 0.30, 0.28, 0.24, 0.20])
neg_mass = np.array([0.38, 0.45, 0.40, 0.52, 0.36, 0.44, 0.25, 0.22, 0.30, 0.18])

y = np.arange(len(top_features))
bar_height = 0.65

bars_pos = ax.barh(y, pos_mass, height=bar_height, color="#E63946",
                   edgecolor="#FFFFFF", linewidth=2,
                   label="Positive SHAP Mass (→ Default)")
bars_neg = ax.barh(y, -neg_mass, height=bar_height, color="#2E86AB",
                   edgecolor="#FFFFFF", linewidth=2,
                   label="Negative SHAP Mass (→ Non-Default)")

ax.axvline(0, color="#222222", linewidth=3)

for i in range(len(top_features)):
    ax.text(pos_mass[i] + 0.02, i, f"+{pos_mass[i]:.2f}",
            va="center", fontsize=16, fontweight="bold", color="#E63946")
    ax.text(-neg_mass[i] - 0.02, i, f"-{neg_mass[i]:.2f}",
            va="center", ha="right", fontsize=16, fontweight="bold",
            color="#2E86AB")

ax.set_yticks(y)
ax.set_yticklabels(top_features, fontsize=18, fontweight="bold")
ax.set_xlabel("Total SHAP Mass", fontsize=24, fontweight="bold")
# ax.set_title("Positive vs Negative SHAP Contribution (Global)",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(-0.75, 1.05)
ax.set_ylim(-0.5, 13.5)
ax.grid(True, axis="x", linestyle=":", color="#CCCCCC", linewidth=1.2)
ax.legend(loc="upper right", frameon=False)

fig.savefig("graph15_shap_pos_neg_stack.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 16: SHAP summary by loan grade (heatmap)
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(44)
grades = ["A", "B", "C", "D", "E", "F", "G"]
n_g = len(grades)

# Mean SHAP per feature per grade (rows=features, cols=grades)
mean_shap = np.zeros((len(top_features), n_g))
base = np.array([0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.035, 0.03, 0.025, 0.02])
for i, b in enumerate(base):
    # int_rate/grade effects grow stronger toward lower grades
    trend = np.linspace(0.4, 1.6, n_g) if i in (0, 6, 7) else np.linspace(0.8, 1.1, n_g)
    mean_shap[i, :] = b * trend + np.random.normal(0, 0.006, n_g)

im = ax.imshow(mean_shap, cmap="RdYlBu_r", aspect="auto",
               vmin=0, vmax=mean_shap.max())

ax.set_xticks(range(n_g))
ax.set_xticklabels([f"Grade {g}" for g in grades], fontsize=20,rotation=30,
                   fontweight="bold")
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features, fontsize=20, fontweight="bold")
ax.set_xlabel("Loan Grade", fontsize=24, fontweight="bold")
ax.set_ylabel("Feature", fontsize=24, fontweight="bold")
# ax.set_title("Mean SHAP Value by Loan Grade",
#              fontsize=26, fontweight="bold", pad=25)

for i in range(len(top_features)):
    for j in range(n_g):
        val = mean_shap[i, j]
        color = "#FFFFFF" if val > mean_shap.max() * 0.65 else "#222222"
        ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                fontsize=12, fontweight="bold", color=color)

cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label("Mean SHAP Value", fontsize=22, fontweight="bold")
cbar.ax.tick_params(labelsize=24)

fig.savefig("graph16_shap_by_grade.jpeg", **SAVE_KW)
plt.close(fig)

print("All 4 Stage-4 graphs saved as 600-DPI JPEG.")