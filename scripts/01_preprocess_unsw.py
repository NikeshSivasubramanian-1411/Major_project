# scripts/01_preprocess_unsw.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

os.makedirs("data/processed", exist_ok=True)

def preprocess(train_path, test_path, outpath):
    # Load datasets
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Combine for full dataset
    df = pd.concat([train_df, test_df], ignore_index=True)

    # Drop non-useful columns (like id)
    drop_cols = [c for c in df.columns if "id" in c.lower()]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Convert labels -> binary (normal = 0, attack = 1)
    df['attack_cat'] = df['attack_cat'].astype(str)
    df['binary_label'] = np.where(df['attack_cat'].str.lower().isin(
        ["normal", "benign", "normal."]), 0, 1)

    # Select numeric features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    X = df[numeric_cols].fillna(0)
    y = df['binary_label'].values

    # Normalize features
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Save scaler
    joblib.dump(scaler, "data/processed/scaler_unsw.pkl")

    # Save processed dataset
    out_df = pd.DataFrame(Xs, columns=numeric_cols)
    out_df['label'] = y
    out_df.to_parquet(outpath, index=False)

    print("✅ Saved processed dataset at:", outpath)
    print("✅ Features:", len(numeric_cols), " Samples:", len(out_df))

if __name__ == "__main__":
    preprocess(
        "data/raw/UNSW-NB15/UNSW_NB15_training-set.csv",
        "data/raw/UNSW-NB15/UNSW_NB15_testing-set.csv",
        "data/processed/unsw_processed.parquet"
    )
