# scripts/11_evaluate_results.py
import pandas as pd
import joblib
from sklearn.metrics import classification_report, accuracy_score

print("🔄 Loading model, scaler, and preprocessed test data...")

# adjust model file if needed
model = joblib.load("models/ids_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

df_test = pd.read_csv("data/test_preprocessed.csv")

print(f"📂 Test dataset shape: {df_test.shape}")

if "label" not in df_test.columns:
    raise ValueError("❌ 'label' column not found in data/test_preprocessed.csv. Run scripts/12_add_label_to_preprocessed.py first.")

X_test = df_test.drop(columns=["label"])
y_test = df_test["label"]

# align columns
X_test = X_test[feature_columns]

# scale
X_test_scaled = scaler.transform(X_test)

y_pred = model.predict(X_test_scaled)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

print("✅ Evaluation complete.")

