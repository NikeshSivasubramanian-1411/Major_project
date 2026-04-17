import pandas as pd
import os

RAW_DIR = "../data/raw"
PROCESSED_DIR = "../data/processed"

os.makedirs(PROCESSED_DIR, exist_ok=True)

def preprocess_dataset(dataset_name):
    input_path = os.path.join(RAW_DIR, dataset_name)
    output_file = os.path.join(PROCESSED_DIR, f"{dataset_name}.csv")

    all_files = [os.path.join(input_path, f) for f in os.listdir(input_path) if f.endswith(".csv")]

    # Open file once and append chunks gradually
    first_file = True
    for f in all_files:
        print(f"📂 Processing {f} ...")
        try:
            for chunk in pd.read_csv(f, encoding="latin1", low_memory=False, on_bad_lines="skip", chunksize=50000):
                chunk = chunk.dropna().drop_duplicates()
                if first_file:
                    chunk.to_csv(output_file, mode="w", index=False)
                    first_file = False
                else:
                    chunk.to_csv(output_file, mode="a", index=False, header=False)
        except Exception as e:
            print(f"❌ Error with {f}: {e}")

    print(f"✅ {dataset_name} processed → {output_file}")


if __name__ == "__main__":
    preprocess_dataset("CICIDS2017")
    preprocess_dataset("UNSW-NB15")

