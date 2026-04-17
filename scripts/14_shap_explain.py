import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt

print("🔄 Loading model, scaler, and feature list...")
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Get feature list from scaler if available
try:
    feature_columns = list(scaler.feature_names_in_)
    print(f"✅ Loaded feature list from scaler.feature_names_in_ ({len(feature_columns)} features).")
except:
    feature_columns = joblib.load("models/feature_columns.pkl")
    print(f"✅ Loaded feature list from feature_columns.pkl ({len(feature_columns)} features).")

print(f"📊 Training feature count: {len(feature_columns)}")

# Load preprocessed file
df = pd.read_csv("data/test_preprocessed.csv")
print(f"📂 Loaded preprocessed test file: data/test_preprocessed.csv")
print(f"📐 Preprocessed file shape: {df.shape}")

# Drop label if exists
if "label" in df.columns:
    df = df.drop(columns=["label"])
    print("⚠️ Dropping 'label' column from preprocessed file for explanations.")

# Align with training features
for col in feature_columns:
    if col not in df.columns:
        df[col] = 0
        print(f"⚠️ Added missing column: {col}")

extra_cols = [c for c in df.columns if c not in feature_columns]
if extra_cols:
    df = df.drop(columns=extra_cols)
    print(f"⚠️ Dropped {len(extra_cols)} extra columns: {extra_cols[:10]}...")

df = df[feature_columns]
print(f"📏 Final aligned test data shape: {df.shape}")

# ⚡ SAMPLE for SHAP to avoid memory issues
sample_size = 5000
if len(df) > sample_size:
    df_sample = df.sample(sample_size, random_state=42)
    print(f"🧪 Using a sample of {sample_size} rows for SHAP (instead of {len(df)})")
else:
    df_sample = df

# Scale
X_test_scaled = scaler.transform(df_sample)

# SHAP
print("🧮 Running SHAP explanations (TreeExplainer)...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)

# Plot summary
plt.title("SHAP Summary Plot")
shap.summary_plot(shap_values, df_sample, show=False)
plt.savefig("models/shap_summary.png")
plt.close()
print("✅ SHAP summary plot saved at models/shap_summary.png")

# Plot feature importance
shap.summary_plot(shap_values, df_sample, plot_type="bar", show=False)
plt.savefig("models/shap_feature_importance.png")
plt.close()
print("✅ SHAP feature importance plot saved at models/shap_feature_importance.png")

