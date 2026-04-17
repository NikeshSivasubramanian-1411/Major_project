import pandas as pd, sys, joblib, json

if len(sys.argv) < 2:
    print("Usage: python3 scripts/07_preprocess_sample.py <raw_sample_csv>")
    sys.exit(1)

input_file = sys.argv[1]
output_file = "data/sample_preprocessed.csv"

print(f"🔄 Preprocessing {input_file}")

df = pd.read_csv(input_file, on_bad_lines="skip")

# Drop labels if present
for col in ["label", "binary_label"]:
    if col in df.columns:
        df = df.drop(columns=[col])

# Load expected features
with open("models/feature_columns.json") as f:
    expected_features = json.load(f)

# Add missing columns
for col in expected_features:
    if col not in df.columns:
        df[col] = 0

# Reorder and drop extras
df = df[expected_features]

df.to_csv(output_file, index=False)
print(f"✅ Saved preprocessed sample to {output_file}")

