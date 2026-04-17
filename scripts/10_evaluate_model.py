import pandas as pd
import joblib
import os
from sklearn.preprocessing import LabelEncoder

print("🔄 Loading model and scaler...")
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

print("📂 Loading test data...")
df_test = pd.read_csv("data/test.csv", low_memory=False)

# Identify label column
label_col = None
for c in df_test.columns:
    if c.lower() in ["label", "binary_label", "0.4"]:
        label_col = c
        break

if label_col:
    print(f"⚠️ Dropping column '{label_col}' (label column)")
    y_test = df_test[label_col]
    X_test = df_test.drop(columns=[label_col])
else:
    print("⚠️ No explicit label column found, using full dataset for inference")
    y_test = None
    X_test = df_test

# Encode categorical columns if any
for col in X_test.columns:
    if X_test[col].dtype == "object":
        print(f"🔠 Encoding categorical column: {col}")
        le = LabelEncoder()
        X_test[col] = le.fit_transform(X_test[col].astype(str))

print("📏 Scaling test features...")
X_test_scaled = scaler.transform(X_test)

print("🤖 Running predictions...")
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]  # probability of attack

# Attach predictions back to dataframe
results = df_test.copy()
results["prediction"] = y_pred
results["attack_probability"] = y_prob

# Ensure results folder exists
os.makedirs("results", exist_ok=True)

# Save
results.to_csv("results/test_predictions.csv", index=False)
print("✅ Predictions saved to results/test_predictions.csv")

# If labels exist, print quick report
if y_test is not None:
    from sklearn.metrics import classification_report
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))
