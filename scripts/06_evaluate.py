# scripts/06_evaluate.py
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns

print("🔄 Loading data, scaler, and model...")

# Paths
data_path = "data/processed/unsw_processed.parquet"
scaler_path = "data/processed/scaler_unsw.pkl"
model_path = "models/random_forest.pkl"

# Load data
df = pd.read_parquet(data_path)

# Load scaler and model
scaler = joblib.load(scaler_path)
model = joblib.load(model_path)

# Get features
scaler_features = getattr(scaler, "feature_names_in_", df.columns.tolist())
model_features = model.feature_names_in_

# Align features
valid_features = [f for f in scaler_features if f in model_features]

print(f"✅ Model expects {len(model_features)} features")
print(f"✅ Scaler expects {len(scaler_features)} features")
print(f"🎯 Using intersection: {len(valid_features)} features")

# Prepare X
X = df[valid_features]

# Fix labels: map -1 → 0 (Normal), keep 1 → 1 (Attack)
# Force binary: map -1 → 0 (Normal), keep 1 → 1 (Attack)
# Force binary labels: -1 → 0 (Normal), 0 → 0 (Normal), 1 → 1 (Attack)
y = (
    df["binary_label"]
    .map({-1: 0, 0: 0, 1: 1})
    .fillna(0)        # fill missing values with Normal (0)
    .astype(int)
)


# Scale features
X_scaled = scaler.transform(df[scaler_features])
X_scaled = pd.DataFrame(X_scaled, columns=scaler_features)
X_final = X_scaled[model_features]

# Predictions
if hasattr(model, "predict_proba"):
    y_proba = model.predict_proba(X_final)[:, 1]  # attack probability
    y_pred = (y_proba >= 0.5).astype(int)
else:
    y_pred = model.predict(X_final)
    y_proba = None

# Report
print("\n📊 Classification Report:")
print(classification_report(y, y_pred, digits=4, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal", "Attack"],
            yticklabels=["Normal", "Attack"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("evaluation_confusion_matrix.png")
print("💾 Saved confusion matrix as evaluation_confusion_matrix.png")

# ROC Curve
if y_proba is not None:
    auc = roc_auc_score(y, y_proba)
    fpr, tpr, _ = roc_curve(y, y_proba, pos_label=1)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("evaluation_roc_curve.png")
    print(f"💾 Saved ROC curve as evaluation_roc_curve.png (AUC = {auc:.4f})")

