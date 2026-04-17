#!/usr/bin/env python3
import pandas as pd
from sklearn.model_selection import train_test_split
import os

print("🔄 Loading preprocessed dataset...")

# Path
dataset_path = "data/preprocessed.csv"
print(f"📂 Using dataset: {dataset_path}")

# Load safely (skip bad lines)
df = pd.read_csv(dataset_path, on_bad_lines="skip", low_memory=False)
print(f"✅ Loaded dataset with shape: {df.shape}")

# Drop useless unnamed columns
df = df.drop(columns=[col for col in df.columns if "Unnamed" in col or col.strip() == ""], errors="ignore")
print(f"🧹 Cleaned dataset shape: {df.shape}")

# Detect label column → assume last one if no known names
label_col = None
for col in ["binary_label", "label", "attack_cat"]:
    if col in df.columns:
        label_col = col
        break

if label_col is None:
    label_col = df.columns[-1]  # last column
    print(f"⚠️ No standard label column found, using last column: {label_col}")

# Ensure label column is numeric (0/1)
df[label_col] = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int)

# Features & target
X = df.drop(columns=[label_col])
y = df[label_col]

print(f"📊 Features shape: {X.shape}, Target shape: {y.shape}")

# Split dataset
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# Save outputs
os.makedirs("data", exist_ok=True)
X_train.join(y_train).to_csv("data/train.csv", index=False)
X_val.join(y_val).to_csv("data/val.csv", index=False)
X_test.join(y_test).to_csv("data/test.csv", index=False)

print("✅ Dataset split complete:")
print(f"   🔹 Train: {X_train.shape}, {y_train.shape}")
print(f"   🔹 Val:   {X_val.shape}, {y_val.shape}")
print(f"   🔹 Test:  {X_test.shape}, {y_test.shape}")

