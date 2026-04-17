import sys
import pandas as pd
import joblib

# -------------------------------
# 1. Usage
# -------------------------------
if len(sys.argv) != 2:
    print("❌ Usage: python3 scripts/05_predict.py <csv_file>")
    sys.exit(1)

CSV_PATH = sys.argv[1]

# -------------------------------
# 2. Load Scaler + Model
# -------------------------------
print("🔄 Loading scaler and model...")
scaler = joblib.load("data/processed/scaler_unsw.pkl")
model = joblib.load("models/random_forest.pkl")

# -------------------------------
# 3. Load CSV
# -------------------------------
print(f"📂 Loading new samples from {CSV_PATH}")
df_new = pd.read_csv(CSV_PATH)

# -------------------------------
# 4. Fix for scaler mismatch
# -------------------------------
# Add dummy label columns if missing
for col in ["label", "binary_label"]:
    if col not in df_new.columns:
        print(f"⚠️ Adding dummy column: {col}")
        df_new[col] = 0

# Apply scaler (expects label+binary_label)
X_scaled_full = scaler.transform(df_new)

# Build DataFrame with correct feature names
scaled_df = pd.DataFrame(X_scaled_full, columns=scaler.feature_names_in_)

# Drop label cols (model doesn’t need them)
scaled_df = scaled_df.drop(columns=["label", "binary_label"])

# -------------------------------
# 5. Predict
# -------------------------------
X_new = scaled_df
y_pred = model.predict(X_new)
y_prob = model.predict_proba(X_new)

# -------------------------------
# 6. Save & Print
# -------------------------------
label_map = {0: "Normal", 1: "Attack"}
results = pd.DataFrame({
    "Prediction": [label_map[i] for i in y_pred],
    "Prob_Normal": y_prob[:, 0],
    "Prob_Attack": y_prob[:, 1]
})

print("✅ Predictions:")
print(results.head(20))
results.to_csv("predictions_output.csv", index=False)
print("💾 Saved all predictions to predictions_output.csv")

