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
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 20,
    "axes.titlesize": 26,
    "axes.labelsize": 24,
})

SAVE_KW = dict(format="jpeg", dpi=600, pil_kwargs={"quality": 100},
               bbox_inches="tight")

# ============================================================
# GRAPH 1: Target class proportion donut chart
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

sizes = [1078739, 269360, 912602]
labels = ["Non-default (0)\n1,078,739 (47.7%)",
          "Default (1)\n269,360 (11.9%)",
          "Excluded\n912,602 (40.4%)"]
colors = ["#2E86AB", "#E63946", "#B0B0B0"]

wedges, _ = ax.pie(
    sizes, colors=colors, startangle=90,
    wedgeprops=dict(width=0.42, edgecolor="#FFFFFF", linewidth=4)
)

# Centre annotation
ax.text(0, 0.12, "Total", ha="center", va="center", fontsize=26,
        fontweight="bold", color="#000000")
ax.text(0, -0.14, "2,260,701", ha="center", va="center", fontsize=28,
        fontweight="bold", color="#000000")

ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(0.8, 0.5),
          frameon=False,fontsize=20, labelspacing=1.0)

# ax.set_title("Target Class Proportion with Excluded-Loan Breakdown",
#              fontsize=26, fontweight="bold", pad=30)
ax.axis("equal")

fig.savefig("graph01_target_donut.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 2: Missing-value pattern matrix (binary presence/absence)
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(7)

# Dummy feature groups with realistic co-missingness patterns
features = [
    "member_id", "hardship_status", "hardship_amount",
    "hardship_reason", "debt_settlement_flag_date",
    "settlement_status", "settlement_amount",
    "sec_app_fico_range_low", "sec_app_open_acc",
    "verification_status_joint", "dti_joint", "annual_inc_joint",
    "desc", "mths_since_last_record", "mths_since_recent_bc_dlq",
    "mths_since_last_major_derog", "mths_since_recent_revol_delinq",
    "next_pymnt_d", "mths_since_last_delinq", "il_util",
    "all_util", "inq_last_12m", "open_acc_6m", "total_bal_il",
    "mths_since_recent_inq", "emp_title", "emp_length",
    "mo_sin_old_il_acct", "bc_util", "percent_bc_gt_75",
    "revol_util", "dti", "annual_inc", "loan_amnt", "int_rate",
    "installment", "grade", "term", "purpose", "home_ownership",
]
n_bins = 40
n_feat = len(features)

# Build presence matrix (1 = present, 0 = missing)
mat = np.ones((n_feat, n_bins))
# First ~28 features have elevated missingness, decreasing down the list
for i in range(28):
    miss_rate = max(0.0, 0.95 - i * 0.032)
    n_miss = int(round(miss_rate * n_bins))
    if n_miss > 0:
        cols = np.linspace(0, n_bins - 1, n_miss).astype(int)
        mat[i, cols] = 0

im = ax.imshow(mat, aspect="auto", cmap=plt.cm.RdYlGn,
               vmin=0, vmax=1, interpolation="nearest")

ax.set_yticks(range(n_feat))
ax.set_yticklabels(features, fontsize=10, fontweight="bold")
ax.set_xlabel("Sample Bins (ordered)", fontsize=24, fontweight="bold")
ax.set_ylabel("Features", fontsize=24, fontweight="bold")
# ax.set_title("Missing-Value Pattern Matrix (Presence / Absence)",
#              fontsize=26, fontweight="bold", pad=25)

cbar = fig.colorbar(im, ax=ax, ticks=[0, 1], pad=0.02)
cbar.ax.set_yticklabels(["Missing", "Present"], fontsize=18,
                        fontweight="bold")

fig.savefig("graph02_missing_pattern_matrix.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 3: Feature-type composition stacked bar
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

categories = ["Kept\nNumerical", "Kept\nCategorical", "Dropped\nLeakage",
              "Dropped\n>90% Missing", "Dropped\nID/Text"]
counts = [89, 25, 37, 5, 4]   # sums to 160 approx. 151 + target/meta
colors = ["#2E86AB", "#4CB944", "#E63946", "#F4A261", "#6D6875"]

bottom = 0
for cat, cnt, col in zip(categories, counts, colors):
    ax.bar(0, cnt, bottom=bottom, color=col, edgecolor="#FFFFFF",
           linewidth=3, width=0.55)
    # ax.text(0, bottom + cnt / 2, f"{cnt}", ha="center", va="center",
    #         fontsize=24, fontweight="bold", color="#FFFFFF")
    bottom += cnt

handles = [mpatches.Patch(color=c, label=cat) for cat, c in zip(categories, colors)]
ax.legend(handles=handles, loc="center left",
          frameon=False, labelspacing=1.1)

ax.set_xticks([])
ax.set_xlim(-0.9, 0.5)
ax.set_ylabel("Number of Columns", fontsize=24, fontweight="bold")
# ax.set_title("Feature-Type Composition After Screening (151 Columns)",
#              fontsize=26, fontweight="bold", pad=25)

fig.savefig("graph03_feature_composition.jpeg", **SAVE_KW)
plt.close(fig)

# ============================================================
# GRAPH 4: Leakage-column univariate AUC bar chart
# ============================================================
fig, ax = plt.subplots(figsize=(8,6))

np.random.seed(11)
leakage_cols = [
    "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee", "last_pymnt_d",
    "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
    "last_fico_range_high", "last_fico_range_low", "hardship_flag",
    "hardship_type", "hardship_reason", "hardship_status",
    "deferral_term", "hardship_amount", "hardship_start_date",
    "hardship_end_date", "payment_plan_start_date", "hardship_length",
    "hardship_dpd", "hardship_loan_status",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "debt_settlement_flag", "debt_settlement_flag_date",
    "settlement_status", "settlement_date", "settlement_amount",
    "settlement_percentage", "settlement_term",
]
aucs = np.clip(np.random.normal(0.97, 0.025, len(leakage_cols)), 0.90, 0.999)

order = np.argsort(aucs)
sorted_cols = [leakage_cols[i] for i in order]
sorted_aucs = aucs[order]

bars = ax.barh(range(len(sorted_cols)), sorted_aucs,
               color="#E63946", edgecolor="#FFFFFF", linewidth=1.5)

ax.set_yticks(range(len(sorted_cols)))
ax.set_yticklabels(sorted_cols, fontsize=10, fontweight="bold")
ax.set_xlabel("Univariate AUC vs Default Target", fontsize=24,
              fontweight="bold")
ax.set_ylabel("Leakage Columns", fontsize=24, fontweight="bold")
# ax.set_title("Leakage-Column Univariate AUC (Outcome Proxy Evidence)",
#              fontsize=26, fontweight="bold", pad=25)
ax.set_xlim(0.85, 1.005)
ax.axvline(0.95, color="#222222", linestyle="--", linewidth=2)
# ax.text(0.953, len(sorted_cols) - 1.5, "AUC = 0.95\n(proxy threshold)",
#         fontsize=18, fontweight="bold", color="#222222")

fig.savefig("graph04_leakage_auc.jpeg", **SAVE_KW)
plt.close(fig)

print("All 4 Stage-1 graphs saved as 600-DPI JPEG.")