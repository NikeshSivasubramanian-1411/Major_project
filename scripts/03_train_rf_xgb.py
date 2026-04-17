import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier

# =====================
# Load Processed Dataset
# =====================
DATA_PATH = "data/processed/unsw_processed.parquet"  # correct file
df = pd.read_parquet(DATA_PATH)

# =====================
# Features and Labels
# =====================
X = df.drop(columns=["label", "binary_label"])
y = df["binary_label"].apply(lambda v: 0 if v<=0 else 1).astype(int)   # ensure labels are 0/1

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# =====================
# Random Forest
# =====================
print("\n✅ Training Random Forest IDS")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

joblib.dump(rf, "models/random_forest.pkl")
print("\n💾 Saved Random Forest model -> models/random_forest.pkl")

# =====================
# XGBoost
# =====================
print("\n✅ Training XGBoost IDS")
xgb = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss"
)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)

print(confusion_matrix(y_test, y_pred_xgb))
print(classification_report(y_test, y_pred_xgb))

joblib.dump(xgb, "models/xgboost.pkl")
print("\n💾 Saved XGBoost model -> models/xgboost.pkl")

