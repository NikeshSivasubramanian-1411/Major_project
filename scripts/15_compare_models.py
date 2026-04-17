import pandas as pd

data = {
    "Model": ["Random Forest", "Random Forest + SMOTE"],
    "Accuracy": [0.9964, 1.0000],
    "Precision (Attack)": [0.99, 1.00],
    "Recall (Attack)": [0.98, 1.00],
    "F1-score (Attack)": [0.99, 1.00]
}

df = pd.DataFrame(data)
df.to_csv("models/model_comparison.csv", index=False)
print(df)
