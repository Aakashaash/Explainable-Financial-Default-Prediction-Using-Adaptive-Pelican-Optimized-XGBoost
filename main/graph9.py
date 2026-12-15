
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Confusion Matrix
TN = 160516
FP = 1295
FN = 323
TP = 40081

y_true = [0] * (TN + FP) + [1] * (FN + TP)
y_pred = (
    [0] * TN + [1] * FP +
    [0] * FN + [1] * TP
)

# Calculate Metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

specificity = TN / (TN + FP)

# Confusion Matrix
cm = np.array([
    [TN, FP],
    [FN, TP]
])

# Font Configuration
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['font.size'] = 24

# Create Overall Figure
fig, ax = plt.subplots(figsize=(8,6))

# Heatmap
sns.heatmap(
    cm,
    annot=True,
    fmt=',d',
    cmap='Blues',
    linewidths=2,
    linecolor='black',
    cbar=True,
    square=True,
    annot_kws={
        'size': 24,
        'weight': 'bold',
        'family': 'Times New Roman'
    },
    xticklabels=[
        'Non-default (0)',
        'Default (1)'
    ],
    yticklabels=[
        'Non-default (0)',
        'Default (1)'
    ],
    ax=ax
)

# Axis Labels
ax.set_xlabel(
    'Predicted Class',
    fontsize=24,
    fontweight='bold',
    fontname='Times New Roman',
    labelpad=20
)

ax.set_ylabel(
    'Actual Class',
    fontsize=24,
    fontweight='bold',
    fontname='Times New Roman',
    labelpad=20
)

# ax.set_title(
#     'Overall Confusion Matrix',
#     fontsize=24,
#     fontweight='bold',
#     fontname='Times New Roman',
#     pad=25
# )

# Tick Formatting
ax.tick_params(axis='both', labelsize=24)

for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontname('Times New Roman')
    label.set_fontweight('bold')

# Performance Metrics
# metrics_text = (
#     f'Accuracy     : {accuracy * 100:.2f}%\n'
#     f'Precision    : {precision * 100:.2f}%\n'
#     f'Recall       : {recall * 100:.2f}%\n'
#     f'Specificity  : {specificity * 100:.2f}%\n'
#     f'F1-Score     : {f1 * 100:.2f}%'
# )

# fig.text(
#     0.5, 0.015,
#     metrics_text,
#     ha='center',
#     va='bottom',
#     fontsize=20,
#     fontweight='bold',
#     fontname='Times New Roman',
#     linespacing=1.5
# )

# Layout
plt.tight_layout()

# Save High-Resolution JPEG
plt.savefig(
    'Overall_Confusion_Matrix.jpg',
    format='jpeg',
    dpi=600,
    bbox_inches='tight',
    pil_kwargs={'quality': 100}
)

plt.show()

# Print Metrics
print("OVERALL CLASSIFICATION METRICS")
print("--------------------------------")
print(f"Accuracy    : {accuracy * 100:.4f}%")
print(f"Precision   : {precision * 100:.4f}%")
print(f"Recall      : {recall * 100:.4f}%")
print(f"Specificity : {specificity * 100:.4f}%")
print(f"F1-Score    : {f1 * 100:.4f}%")
