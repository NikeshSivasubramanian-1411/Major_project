# scripts/02_train_baseline.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# Load processed dataset
df = pd.read_parquet("data/processed/unsw_processed.parquet")

# Separate features (X) and labels (y)
X = df.drop(columns=["label", "binary_label"], errors="ignore")  # drop label columns
y = df["label"]

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)

# Evaluation
print("✅ Logistic Regression Baseline IDS")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
