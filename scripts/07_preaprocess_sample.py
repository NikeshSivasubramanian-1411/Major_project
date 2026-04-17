# scripts/07_preprocess_sample.py
import pandas as pd
import sys
import joblib

if len(sys.argv) < 2:
    print("❌ Usage: python3 scripts/07_preprocess_sample.py <raw_sample_csv>")
    sys.exit(1)

input_file = sys.argv[1]
output_file = "data/sample_preprocessed.csv"

print(f"🔄 Preprocessing sample file: {input_file}")

# Load raw sample with flexible parsing
try:
    df = pd.read_csv(input_file, on_bad_lines="skip")
except Exception as e:
    print(f"❌ Failed to read sample file: {e}")
    sys.exit(1)

# Drop label if exists
if "label" in df.columns:
    df = df.drop(columns=["label"])

# Load scaler to align columns
scaler = joblib.load("models/scaler.pkl")

# Match columns with training features
expected_features = scaler.feature_names_in_
for col in expected_features:
    if col not in df.columns:
        df[col] = 0  # add missing with default value

# Ensure correct order
df = df[expected_features]

df.to_csv(output_file, index=False)
print(f"✅ Preprocessed sample saved to {output_file}")
