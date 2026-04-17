#!/usr/bin/env python3
import os
import pandas as pd

UNSW_DIR = "data/raw/UNSW-NB15"
CICIDS_DIR = "data/raw/CICIDS2017"
OUTPUT_FILE = "data/processed/preprocessed.csv"

unsw_files = [
    os.path.join(UNSW_DIR, f) for f in os.listdir(UNSW_DIR)
    if f.endswith(".csv") and "features" not in f.lower() and "list" not in f.lower()
]

cicids_files = [
    os.path.join(CICIDS_DIR, f) for f in os.listdir(CICIDS_DIR)
    if f.endswith(".csv")
]

def process_unsw(file, writer):
    try:
        for chunk in pd.read_csv(file, chunksize=100000, low_memory=False, encoding="utf-8", on_bad_lines="skip"):
            if "label" in chunk.columns:
                chunk["binary_label"] = chunk["label"].apply(lambda x: 0 if str(x).strip().lower() in ["normal", "0"] else 1)
            chunk.to_csv(writer, index=False, header=writer.tell()==0, mode="a")
    except Exception as e:
        print(f"❌ Error reading {file}: {e}")

def process_cicids(file, writer):
    try:
        for chunk in pd.read_csv(file, chunksize=100000, low_memory=False, encoding="utf-8", on_bad_lines="skip"):
            if "Label" in chunk.columns:
                chunk = chunk.rename(columns={"Label": "label"})
                chunk["binary_label"] = chunk["label"].apply(lambda x: 0 if str(x).upper() == "BENIGN" else 1)
            chunk.to_csv(writer, index=False, header=writer.tell()==0, mode="a")
    except Exception as e:
        print(f"❌ Error reading {file}: {e}")

print("🔄 Streaming raw datasets...")

# Remove old output file if exists
if os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)

with open(OUTPUT_FILE, "a", encoding="utf-8") as writer:
    for f in unsw_files:
        print(f"➡️ Processing {f}")
        process_unsw(f, writer)

    for f in cicids_files:
        print(f"➡️ Processing {f}")
        process_cicids(f, writer)

print(f"💾 Finished. Preprocessed dataset saved at {OUTPUT_FILE}")
