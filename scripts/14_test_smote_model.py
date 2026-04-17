import pandas as pd
import joblib
from sklearn.metrics import classification_report, accuracy_score

print("🔄 Loading SMOTE model artifacts...")
model = joblib.load("models/rf_smote_model.pkl")
scaler = joblib.load("models/scaler_smote.pkl")
imputer = joblib.load("models/imputer_smote.pkl")

print("📂 Loading test dataset...")
df_test = pd.read_csv("data/splits/test.csv", low_memory=False)

label_col = "label"
X_test = df_test.drop(columns=[label_col])
y_test = df_test[label_col]

print("🧹 Imputing & scaling test data...")
X_test = imputer.transform(X_test)
X_test = scaler.transform(X_test)

print("\n📊 TEST RESULTS (SMOTE MODEL):")
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))
print("✅ Test Accuracy:", accuracy_score(y_test, y_pred))
