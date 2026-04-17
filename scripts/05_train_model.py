import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

print("🔄 Loading dataset splits...")

train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/val.csv")

# Auto-detect label column
possible_labels = ["binary_label", "label", "attack_cat", "0.4"]
label_col = None
for col in possible_labels:
    if col in train_df.columns:
        label_col = col
        break
if not label_col:
    raise ValueError("❌ Could not find a label column!")

print(f"✅ Using label column: {label_col}")

# Drop non-numeric columns (e.g. IPs, protocols)
X_train = train_df.drop(columns=[label_col]).select_dtypes(include=[np.number])
y_train = train_df[label_col]

X_val = val_df.drop(columns=[label_col]).select_dtypes(include=[np.number])
y_val = val_df[label_col]

print(f"📊 Train: {X_train.shape}, Val: {X_val.shape}")

# Scale numeric features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Train model
print("🌲 Training RandomForest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train)

# Evaluate
y_val_pred = model.predict(X_val_scaled)
print("\n📊 Validation Results:")
print(classification_report(y_val, y_val_pred))
print("✅ Validation Accuracy:", accuracy_score(y_val, y_val_pred))

# Save model + scaler + feature columns
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(model, "models/ids_model.pkl")
joblib.dump(list(X_train.columns), "models/feature_columns.pkl")

print("💾 Model, scaler, and features saved in models/")

