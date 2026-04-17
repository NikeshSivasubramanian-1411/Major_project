# scripts/12_add_label_to_preprocessed.py
import sys
import pandas as pd

if len(sys.argv) != 3:
    print("Usage: python3 scripts/12_add_label_to_preprocessed.py <raw_test.csv> <preprocessed_test.csv>")
    sys.exit(1)

raw_file = sys.argv[1]
proc_file = sys.argv[2]

raw = pd.read_csv(raw_file, low_memory=False)
proc = pd.read_csv(proc_file)

print("🔹 Columns in raw test file:", raw.columns.tolist())
print("🔹 Columns in preprocessed file:", proc.columns.tolist())

# ---- CHANGE THIS LINE to the actual label column name you saw in step 1 ----
label_column_name = "0.4"  # e.g. "Label", "class", "attack_cat"

if label_column_name not in raw.columns:
    raise ValueError(f"Column '{label_column_name}' not found in raw test.csv")

proc["label"] = raw[label_column_name]

proc.to_csv(proc_file, index=False)
print(f"✅ Added '{label_column_name}' column as 'label' to {proc_file}")
