import pandas as pd
import joblib
import sys

if len(sys.argv) < 2:
    print("❌ Usage: python3 scripts/06_predict.py <input_csv>")
    sys.exit(1)

input_file = sys.argv[1]

print("🔄 Loading scaler and model...")
scaler = joblib.load("models/scaler.pkl")
model = joblib.load("models/ids_model.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

print(f"📂 Loading new samples from {input_file}")
df = pd.read_csv(input_file)

# Keep only the same numeric features used in training
X_new = df[feature_columns]

print("📊 Scaling features...")
X_new_scaled = scaler.transform(X_new)

print("🤖 Making predictions...")
predictions = model.predict(X_new_scaled)
probas = model.predict_proba(X_new_scaled)[:, 1]  # probability of class 1

df["prediction"] = predictions
df["attack_probability"] = probas.round(3)

output_file = "data/predictions.csv"
df.to_csv(output_file, index=False)

print(f"✅ Predictions saved to {output_file}")
print(df.head())

