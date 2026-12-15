# import numpy as np
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches

# # ============================================================
# # GLOBAL STYLE: Times New Roman, bold, size 24
# # ============================================================
# plt.rcParams.update({
#     "font.family": "Times New Roman",
#     "font.weight": "bold",
#     "font.size": 24,
#     "axes.labelweight": "bold",
#     "axes.titleweight": "bold",
#     "xtick.labelsize": 24,
#     "ytick.labelsize": 24,
#     "legend.fontsize": 18,
#     "axes.titlesize": 26,
#     "axes.labelsize": 24,
# })

# SAVE_KW = dict(format="jpeg", dpi=600, pil_kwargs={"quality": 100},
#                bbox_inches="tight")

# # ============================================================
# # GRAPH 19: Default rate by feature bin with SHAP overlay (dual-axis)
# # ============================================================
# fig, ax = plt.subplots(figsize=(8,6))

# np.random.seed(51)

# # int_rate deciles (bin midpoints)
# decile_labels = ["D1", "D2", "D3", "D4", "D5",
#                  "D6", "D7", "D8", "D9", "D10"]
# bin_mid_intrate = np.array([5.5, 7.2, 8.8, 10.3, 11.8,
#                             13.4, 15.1, 17.0, 19.6, 24.5])

# # Observed default rate per decile (rises with int_rate)
# default_rate = np.array([0.04, 0.06, 0.08, 0.11, 0.14,
#                          0.18, 0.23, 0.29, 0.36, 0.47])
# default_rate += np.random.normal(0, 0.008, 10)
# default_rate = np.clip(default_rate, 0.01, 0.65)

# # Mean SHAP value per decile (also rises, aligned in direction)
# mean_shap = np.array([-0.055, -0.040, -0.025, -0.010, 0.005,
#                       0.022, 0.040, 0.060, 0.085, 0.120])
# mean_shap += np.random.normal(0, 0.004, 10)

# x = np.arange(len(decile_labels))

# # Left axis: observed default rate (bars)
# bars = ax.bar(x, default_rate, width=0.62, color="#2E86AB",
#               edgecolor="#FFFFFF", linewidth=2,
#               label="Observed Default Rate")

# # Right axis: mean SHAP value (line)
# ax2 = ax.twinx()
# ax2.plot(x, mean_shap, color="#E63946", linewidth=5,
#          marker="o", markersize=14, markerfacecolor="#E63946",
#          markeredgecolor="#FFFFFF", markeredgewidth=3,
#          label="Mean SHAP Value (int_rate)")
# ax2.axhline(0, color="#222222", linestyle="--", linewidth=2.5)

# # Annotate bars with default rate
# for i, v in enumerate(default_rate):
#     ax.text(x[i], v + 0.012, f"{v*100:.1f}%", ha="center", va="bottom",
#             fontsize=15, fontweight="bold", color="#1B4F63")

# ax.set_xticks(x)
# ax.set_xticklabels([f"{l}\n({m:.1f}%)" for l, m in zip(decile_labels, bin_mid_intrate)],
#                    fontsize=16, fontweight="bold")
# ax.set_xlabel("Interest Rate Decile (Bin Midpoint)", fontsize=24,
#               fontweight="bold")
# ax.set_ylabel("Observed Default Rate", fontsize=24, fontweight="bold",
#               color="#2E86AB")
# ax.tick_params(axis="y", labelcolor="#2E86AB", labelsize=18)
# ax.set_ylim(0, 0.58)

# ax2.set_ylabel("Mean SHAP Value", fontsize=24, fontweight="bold",
#                color="#E63946")
# ax2.tick_params(axis="y", labelcolor="#E63946", labelsize=18)
# ax2.set_ylim(-0.08, 0.16)

# ax.set_title("Default Rate by Interest-Rate Decile with SHAP Overlay",
#              fontsize=26, fontweight="bold", pad=25)
# ax.grid(True, axis="y", linestyle=":", color="#CCCCCC", linewidth=1.0)

# # Combined legend
# h1, l1 = ax.get_legend_handles_labels()
# h2, l2 = ax2.get_legend_handles_labels()
# ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False)

# fig.savefig("graph19_defaultrate_shap_overlay.jpeg", **SAVE_KW)
# plt.close(fig)

# # ============================================================
# # GRAPH 20: Risk-tier segmentation scatter
# # ============================================================
# fig, ax = plt.subplots(figsize=(8,6))

# np.random.seed(52)

# # Simulate borrowers: non-default (0) and default (1)
# n0 = 1200
# n1 = 600

# # Non-default: mostly low predicted prob, SHAP int_rate near/below zero
# prob0 = np.random.beta(1.8, 7.0, n0)
# shap0 = np.random.normal(-0.02, 0.045, n0) + 0.12 * prob0
# loan0 = np.random.uniform(2000, 35000, n0)

# # Default: mostly higher predicted prob, SHAP int_rate positive
# prob1 = np.random.beta(4.5, 2.5, n1)
# shap1 = np.random.normal(0.06, 0.055, n1) + 0.14 * prob1
# loan1 = np.random.uniform(2000, 35000, n1)

# # Clip and scale sizes
# prob0 = np.clip(prob0, 0.001, 0.999)
# prob1 = np.clip(prob1, 0.001, 0.999)
# shap0 = np.clip(shap0, -0.25, 0.35)
# shap1 = np.clip(shap1, -0.25, 0.35)

# size0 = (loan0 / 35000) * 180 + 20
# size1 = (loan1 / 35000) * 180 + 20

# # Plot non-default first (bottom), default on top
# ax.scatter(prob0, shap0, s=size0, c="#2E86AB", alpha=0.45,
#            edgecolors="#1B4F63", linewidths=0.8,
#            label="True Non-Default (0)")
# ax.scatter(prob1, shap1, s=size1, c="#E63946", alpha=0.55,
#            edgecolors="#A4161A", linewidths=0.8,
#            label="True Default (1)")

# # Decision threshold and zero-SHAP reference
# ax.axvline(0.42, color="#222222", linestyle="--", linewidth=3)
# ax.axhline(0, color="#6D6875", linestyle=":", linewidth=2.5)

# # Quadrant annotations
# ax.text(0.03, 0.30, "Low prob, high SHAP\n(possible FN region)",
#         fontsize=15, fontweight="bold", color="#A4161A",
#         bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF5F5",
#                   edgecolor="#E63946", linewidth=2))
# ax.text(0.60, 0.30, "High prob, high SHAP\n(confident defaults)",
#         fontsize=15, fontweight="bold", color="#A4161A",
#         bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF5F5",
#                   edgecolor="#E63946", linewidth=2))
# ax.text(0.03, -0.20, "Low prob, low SHAP\n(confident non-defaults)",
#         fontsize=15, fontweight="bold", color="#1B4F63",
#         bbox=dict(boxstyle="round,pad=0.5", facecolor="#F0F8FC",
#                   edgecolor="#2E86AB", linewidth=2))
# ax.text(0.60, -0.20, "High prob, low SHAP\n(possible FP region)",
#         fontsize=15, fontweight="bold", color="#1B4F63",
#         bbox=dict(boxstyle="round,pad=0.5", facecolor="#F0F8FC",
#                   edgecolor="#2E86AB", linewidth=2))

# ax.set_xlabel("Predicted Default Probability", fontsize=24,
#               fontweight="bold")
# ax.set_ylabel("SHAP Value of Top Feature (int_rate)", fontsize=24,
#               fontweight="bold")
# ax.set_title("Risk-Tier Segmentation Scatter (Probability vs SHAP)",
#              fontsize=26, fontweight="bold", pad=25)
# ax.set_xlim(0, 1)
# ax.set_ylim(-0.28, 0.38)
# ax.grid(True, linestyle=":", color="#CCCCCC", linewidth=1.0)
# ax.legend(loc="upper left", frameon=False, markerscale=1.5)

# # Size legend note
# ax.text(0.98, -0.26, "Marker size ∝ loan amount",
#         ha="right", fontsize=15, fontweight="bold", color="#444444")

# fig.savefig("graph20_risk_segmentation_scatter.jpeg", **SAVE_KW)
# plt.close(fig)

# print("All Stage-6 graphs saved as 600-DPI JPEG.")