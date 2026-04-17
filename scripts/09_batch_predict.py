#!/usr/bin/env python3
import pandas as pd
import joblib
import sys
import os

# ==============================
# Batch Prediction Script
# ==============================

if len(sys.argv) < 2:
    print("❌ Usage: python3 scripts/09_batch_predict.py <input_csv>")
    sys.exit(1)

input_csv = sys.argv[1]

print("🔄 Loading scaler, model, and feature columns...")
scaler = joblib.load("models/scaler.pkl")
model = joblib.load("models/ids_model.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

print(f"📂 Loading samples from {input_csv}")
try:
    df = pd.read_csv(input_csv)
except pd.errors.ParserError:
    print("⚠️ CSV is malformed. Retrying with safe loader...")
    df = pd.read_csv(input_csv, engine="python", on_bad_lines="skip")

# Ensure correct columns
for col in feature_columns:
    if col not in df.columns:
        print(f"⚠️ Added missing column: {col}")
        df[col] = 0

# Drop extra columns not used in training
df = df[feature_columns]

# Scale features
X_scaled = scaler.transform(df)

# Predictions
preds = model.predict(X_scaled)
pred_probs = model.predict_proba(X_scaled)

df["prediction"] = preds
df["prob_normal"] = pred_probs[:, 0]
df["prob_attack"] = pred_probs[:, 1]

# Save output
output_csv = "data/batch_predictions.csv"
df.to_csv(output_csv, index=False)

print(f"✅ Batch predictions saved to {output_csv}")

