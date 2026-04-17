#!/usr/bin/env python3
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE

# =========================
# Config
# =========================
train_csv = "data/train.csv"
model_path = "models/model.pkl"
scaler_path = "models/scaler.pkl"
label_col = "0.4"   # last column is the label

print("🔄 Loading training data...")
df = pd.read_csv(train_csv, low_memory=False)

# =========================
# Features and labels
# =========================
if label_col not in df.columns:
    raise ValueError(f"❌ Column '{label_col}' not found in {train_csv}. Found: {df.columns.tolist()}")

X = df.drop(columns=[label_col])
y = df[label_col]

print(f"📂 Dataset shape before cleaning: {X.shape}, Label distribution: {y.value_counts().to_dict()}")

# =========================
# Handle categorical columns
# =========================
for col in X.columns:
    if X[col].dtype == "object":
        print(f"🔠 Encoding categorical column: {col}")
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

print(f"✅ All features numeric now. Shape: {X.shape}")

# =========================
# Handle NaN values
# =========================
print("🛠️ Handling missing values (NaN)...")
imputer = SimpleImputer(strategy="most_frequent")  # could also use "median" for numeric
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

print(f"✅ Missing values handled. Any NaN left? {X.isna().sum().sum()}")

# =========================
# Train-test split
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# Apply SMOTE
# =========================
print("⚖️ Applying SMOTE to balance classes...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"📊 After SMOTE: {X_train_res.shape}, Label distribution: {y_train_res.value_counts().to_dict()}")

# =========================
# Scale features
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_val_scaled = scaler.transform(X_val)

# =========================
# Train model
# =========================
print("🌲 Training RandomForest model...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train_scaled, y_train_res)

# =========================
# Evaluate
# =========================
print("📈 Evaluating on validation set...")
y_pred = model.predict(X_val_scaled)
print(classification_report(y_val, y_pred))

# =========================
# Save model + scaler
# =========================
joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)
print(f"✅ Model saved to {model_path}")
print(f"✅ Scaler saved to {scaler_path}")
