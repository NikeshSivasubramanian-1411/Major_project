import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
import os

# Ensure results/plots directory exists
os.makedirs("results/plots", exist_ok=True)

print("📂 Loading predictions...")
df = pd.read_csv("results/test_predictions.csv")

if "prediction" not in df.columns or "attack_probability" not in df.columns:
    raise ValueError("❌ 'prediction' or 'attack_probability' missing in results/test_predictions.csv")

if "0.4" in df.columns:
    y_true = df["0.4"]   # This is your ground truth (label column)
else:
    raise ValueError("❌ Ground truth label column not found in predictions file")

y_pred_prob = df["attack_probability"]

# ROC Curve
fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic (ROC)")
plt.legend(loc="lower right")
plt.savefig("results/plots/roc_curve.png")
print("✅ ROC curve saved at results/plots/roc_curve.png")

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_true, y_pred_prob)
avg_precision = average_precision_score(y_true, y_pred_prob)

plt.figure()
plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AP = {avg_precision:.2f})')
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend(loc="lower left")
plt.savefig("results/plots/pr_curve.png")
print("✅ Precision-Recall curve saved at results/plots/pr_curve.png")
