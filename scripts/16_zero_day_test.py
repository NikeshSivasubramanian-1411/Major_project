import pandas as pd
import joblib
from sklearn.metrics import classification_report

print("🔄 Loading SMOTE model & scaler...")
model = joblib.load("models/rf_smote_model.pkl")
scaler = joblib.load("models/scaler_smote.pkl")

print("📂 Loading TEST dataset...")
df = pd.read_csv("data/splits/test.csv", low_memory=False)

# Detect label column automatically
for col in ["label", "Label", "class", "0.4"]:
    if col in df.columns:
        label_col = col
        break
else:
    raise ValueError("❌ No label column found")

print(f"🎯 Using label column: {label_col}")

# Select ZERO-DAY attack class (attack = 1)
ZERO_DAY_LABEL = 1

df_zero = df[df[label_col] == ZERO_DAY_LABEL]

print("🧪 Zero-day samples:", df_zero.shape)

X_zero = df_zero.drop(columns=[label_col])
y_zero = df_zero[label_col]

print("📊 Scaling zero-day features...")
X_zero_scaled = scaler.transform(X_zero)

print("🤖 Predicting zero-day attacks...")
y_pred = model.predict(X_zero_scaled)

print("\n📊 ZERO-DAY ATTACK RESULTS:")
print(classification_report(y_zero, y_pred))

