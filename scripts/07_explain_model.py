# scripts/07_explain_model.py
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

print("🔄 Loading model and data...")

# Load model artifacts
model = joblib.load("models/ids_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

# Load a sample of test data
df_test = pd.read_csv("data/test.csv").sample(200, random_state=42)

# Split features & target
X = df_test[feature_columns]
y = df_test[df_test.columns.difference(feature_columns)].iloc[:, 0]  # auto-pick label

# Scale features
X_scaled = scaler.transform(X)

print("🧮 Running SHAP explanations (TreeExplainer)...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_scaled)

# Summary plot (feature importance)
plt.title("Feature Importance (SHAP Summary)")
shap.summary_plot(shap_values, X, show=False)
plt.savefig("models/shap_summary.png", bbox_inches="tight")
plt.close()

# Bar plot of mean absolute SHAP values
plt.title("Mean SHAP Feature Importance")
shap.summary_plot(shap_values, X, plot_type="bar", show=False)
plt.savefig("models/shap_feature_importance.png", bbox_inches="tight")
plt.close()

print("✅ SHAP explanation plots saved in models/:")
print("   - shap_summary.png")
print("   - shap_feature_importance.png")

