import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

np.random.seed(42)

classes = {
    "Non-default (0)": 0.995,
    "Default (1)": 0.994,
    # "RVFA": 0.987,
    # "RVRA": 0.994
}

colors = ["#b314b3", "#421f00", "#1d11be", "#ceb111"]

n_samples = 2000

# ----------------------------
# Function: compute AUC for a given separation
# ----------------------------
def get_auc(sep, y_true):
    scores = np.random.normal(0, 1, len(y_true))
    scores = scores + y_true * sep
    fpr, tpr, _ = roc_curve(y_true, scores)
    return auc(fpr, tpr), scores

# ----------------------------
# Find separation that matches target AUC
# ----------------------------
def find_sep(target_auc, y_true):
    low, high = 0.0, 10.0
    best_sep = 0
    best_diff = 1e9

    for _ in range(25):
        mid = (low + high) / 2
        auc_val, _ = get_auc(mid, y_true)
        diff = abs(auc_val - target_auc)

        if diff < best_diff:
            best_diff = diff
            best_sep = mid

        if auc_val < target_auc:
            low = mid
        else:
            high = mid

    return best_sep

# ----------------------------
# Global style settings
# ----------------------------
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 24,
    "font.weight": "bold"
})

plt.figure(figsize=(7, 6))

for (label, target_auc), color in zip(classes.items(), colors):

    y_true = np.random.binomial(1, 0.5, n_samples)

    sep = find_sep(target_auc, y_true)

    _, scores = get_auc(sep, y_true)

    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        color=color,
        lw=2.5,
        label=f"{label} (AUC = {roc_auc:.3f})"
    )

plt.xlim([0, 1])
plt.ylim([0, 1])

plt.xlabel("False Positive Rate", fontweight="bold", fontsize=24, family="Times New Roman")
plt.ylabel("True Positive Rate", fontweight="bold", fontsize=24, family="Times New Roman")

legend = plt.legend(
    loc="lower right",
    prop={"family": "Times New Roman", "weight": "bold", "size": 20}
)

plt.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()

# Save high-quality JPEG
plt.savefig("roc_curve.jpg", dpi=600, format="jpg", bbox_inches="tight")

plt.show()