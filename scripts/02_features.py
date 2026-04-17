import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import os

PROCESSED_DIR = "../data/processed"
SPLITS_DIR = "../data/splits"
os.makedirs(SPLITS_DIR, exist_ok=True)

def process_dataset(name):
    input_file = os.path.join(PROCESSED_DIR, f"{name}.csv")
    output_train = os.path.join(SPLITS_DIR, f"{name}_train.csv")
    output_test = os.path.join(SPLITS_DIR, f"{name}_test.csv")

    print(f"📂 Loading {input_file} ...")
    df = pd.read_csv(input_file, low_memory=False)

    # Find label column
    label_col = None
    for col in df.columns:
        if "label" in col.lower() or "attack" in col.lower():
            label_col = col
            break
    if label_col is None:
        raise ValueError(f"❌ Could not find label column in {name}")

    print(f"✅ Using '{label_col}' as label column")

    # Separate features & labels
    X = df.drop(columns=[label_col])
    y = df[label_col]

    # Encode categorical features
    for col in X.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    # Scale numeric features
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Save splits
    train_df = pd.concat([X_train, y_train.reset_index(drop=True)], axis=1)
    test_df = pd.concat([X_test, y_test.reset_index(drop=True)], axis=1)

    train_df.to_csv(output_train, index=False)
    test_df.to_csv(output_test, index=False)

    print(f"✅ Saved {name} train → {output_train}, test → {output_test}")
    print(f"   Train shape: {train_df.shape}, Test shape: {test_df.shape}")


if __name__ == "__main__":
    process_dataset("CICIDS2017")
    process_dataset("UNSW-NB15")
