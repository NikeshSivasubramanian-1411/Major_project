import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix

# Use parquet file instead of CSV
DATA_PATH = "data/processed/unsw_processed.parquet"

print("📊 Loading dataset...")
df = pd.read_parquet(DATA_PATH)

if "label" not in df.columns:
    raise ValueError(f"❌ No label column found! Available: {df.columns.tolist()}")


# Drop all label-related columns
X = df.drop(columns=[col for col in df.columns if "label" in col.lower()])
y = df["label"]  # or y = df["binary_label"] depending on what you used during training

# Load models
rf = joblib.load("models/random_forest.pkl")
xgb = joblib.load("models/xgboost.pkl")

# Evaluate
print("\n✅ Random Forest Results")
print(confusion_matrix(y, rf.predict(X)))
print(classification_report(y, rf.predict(X)))

print("\n✅ XGBoost Results")
print(confusion_matrix(y, xgb.predict(X)))
print(classification_report(y, xgb.predict(X)))

