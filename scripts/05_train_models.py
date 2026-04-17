# scripts/05_train_models.py

import pandas as pd
import joblib
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

print("🔄 Loading dataset splits...")

# ✅ Corrected paths
df_train = pd.read_csv("data/splits/train.csv")
df_val   = pd.read_csv("data/splits/val.csv")
df_test  = pd.read_csv("data/splits/test.csv")

print(f"✅ Train: {df_train.shape}, Val: {df_val.shape}, Test: {df_test.shape}")

# ----------------------------
# 🧹 Clean feature names
# ----------------------------
def clean_columns(df):
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    return df

df_train = clean_columns(df_train)
df_val = clean_columns(df_val)
df_test = clean_columns(df_test)

# ----------------------------
# 🎯 Split features and labels
# ----------------------------
label_col = "binary_label" if "binary_label" in df_train.columns else "label"

X_train, y_train = df_train.drop(columns=[label_col]), df_train[label_col]
X_val, y_val     = df_val.drop(columns=[label_col]), df_val[label_col]
X_test, y_test   = df_test.drop(columns=[label_col]), df_test[label_col]

# ----------------------------
# ⚖️ Scale features
# ----------------------------
print("📊 Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled   = scaler.transform(X_val)
X_test_scaled  = scaler.transform(X_test)

# ----------------------------
# 🌲 Train model
# ----------------------------
print("🌲 Training RandomForest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train)

# ----------------------------
# 📈 Validation Results
# ----------------------------
y_val_pred = model.predict(X_val_scaled)
print("\n📊 Validation Results:")
print(classification_report(y_val, y_val_pred, digits=2))
print(f"✅ Validation Accuracy: {accuracy_score(y_val, y_val_pred):.4f}")

# ----------------------------
# 🧪 Test Results
# ----------------------------
y_test_pred = model.predict(X_test_scaled)
print("\n🧪 Test Results:")
print(classification_report(y_test, y_test_pred, digits=2))
print(f"✅ Test Accuracy: {accuracy_score(y_test, y_test_pred):.4f}")

# ----------------------------
# 💾 Save model & scaler
# ----------------------------
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(model, "models/random_forest.pkl")

# Save feature column order for prediction alignment
with open("models/feature_columns.json", "w") as f:
    json.dump(list(X_train.columns), f)

print("💾 Scaler, model, and feature column list saved in models/")
