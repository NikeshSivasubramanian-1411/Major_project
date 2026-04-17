# scripts/12_summary_results.py
import pandas as pd
import matplotlib.pyplot as plt
import os

print("📂 Loading predictions...")
df = pd.read_csv("results/test_predictions.csv", low_memory=False)

print(f"✅ Columns found: {list(df.columns)[:10]} ... (showing first 10)")

# Ensure results directory exists
os.makedirs("results/plots", exist_ok=True)

# Check if ground truth exists
if "binary_label" in df.columns or "label" in df.columns:
    label_col = "binary_label" if "binary_label" in df.columns else "label"
    y_true = df[label_col]
    y_pred = df["prediction"]

    from sklearn.metrics import classification_report, confusion_matrix
    import seaborn as sns

    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred))

    # Confusion matrix plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Attack"],
                yticklabels=["Normal", "Attack"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("results/plots/confusion_matrix.png")
    plt.close()
    print("✅ Confusion matrix saved at results/plots/confusion_matrix.png")

else:
    print("⚠️ No ground truth found. Showing prediction distribution only.")

# Prediction distribution plot
pred_counts = df["prediction"].value_counts()
print("\n📊 Prediction Counts:")
print(pred_counts)

plt.figure(figsize=(5, 5))
pred_counts.plot.pie(autopct="%.2f%%", labels=["Normal", "Attack"], colors=["#66c2a5", "#fc8d62"])
plt.title("Prediction Distribution")
plt.ylabel("")
plt.tight_layout()
plt.savefig("results/plots/prediction_distribution.png")
plt.close()
print("✅ Prediction distribution saved at results/plots/prediction_distribution.png")

# Attack probability histogram
if "attack_probability" in df.columns:
    print("\n📈 Attack Probability Stats:")
    print(df["attack_probability"].describe())

    plt.figure(figsize=(7, 5))
    df["attack_probability"].hist(bins=50, color="skyblue", edgecolor="black")
    plt.title("Attack Probability Histogram")
    plt.xlabel("Probability")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("results/plots/attack_probability_hist.png")
    plt.close()
    print("✅ Attack probability histogram saved at results/plots/attack_probability_hist.png")
