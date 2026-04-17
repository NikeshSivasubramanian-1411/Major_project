import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

# -----------------------------
# Load data
# -----------------------------
print("🔄 Loading training & validation data...")
train_df = pd.read_csv("data/splits/train.csv", low_memory=False)
val_df   = pd.read_csv("data/splits/val.csv", low_memory=False)

# -----------------------------
# Detect label column
# -----------------------------
label_col = "label"
if label_col not in train_df.columns:
    raise ValueError("❌ Label column not found!")

print(f"🎯 Using label column: {label_col}")

X_train = train_df.drop(columns=[label_col])
y_train = train_df[label_col]

X_val = val_df.drop(columns=[label_col])
y_val = val_df[label_col]

# -----------------------------
# Impute missing values (IMPORTANT)
# -----------------------------
print("🧹 Imputing missing values (median)...")
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_val   = imputer.transform(X_val)

# -----------------------------
# Scale features
# -----------------------------
print("📊 Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled   = scaler.transform(X_val)

# -----------------------------
# Apply SMOTE
# -----------------------------
print("⚖️ Applying SMOTE for class imbalance...")
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_train_scaled, y_train)

print("✅ SMOTE class distribution:")
print(pd.Series(y_smote).value_counts())

# -----------------------------
# Train model
# -----------------------------
print("🌲 Training RandomForest with SMOTE...")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(X_smote, y_smote)

# -----------------------------
# Validate
# -----------------------------
print("\n📊 Validation Results (SMOTE Model):")
y_pred = model.predict(X_val_scaled)

print(classification_report(y_val, y_pred))
print("✅ Validation Accuracy:", accuracy_score(y_val, y_pred))

# -----------------------------
# Save artifacts
# -----------------------------
joblib.dump(model, "models/rf_smote_model.pkl")
joblib.dump(scaler, "models/scaler_smote.pkl")
joblib.dump(imputer, "models/imputer_smote.pkl")

print("💾 SMOTE model saved successfully!")
