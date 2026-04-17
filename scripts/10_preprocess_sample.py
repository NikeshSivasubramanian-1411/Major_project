#!/usr/bin/env python3
"""
10_preprocess_sample.py

Usage:
    python3 scripts/10_preprocess_sample.py <input_csv> [output_csv]

This script:
 - Loads scaler and training feature list (from scaler.feature_names_in_ or models/feature_columns.pkl/json).
 - Loads the input CSV (safe parsing).
 - Removes duplicate columns (keeps first occurrence), coerces columns to numeric.
 - Adds any missing training features as zeros, drops extra columns not in training set.
 - Reorders columns to exactly training order, scales using the saved scaler, saves preprocessed CSV.

Output default:
 - If input filename contains 'sample' -> data/sample_preprocessed.csv
 - If input filename contains 'test'   -> data/test_preprocessed.csv
 - Otherwise: data/<input_basename>_preprocessed.csv
"""

import sys
import os
import joblib
import json
import pandas as pd
import numpy as np

def load_feature_list_from_files():
    # Try scaler feature names first, then models/feature_columns.pkl/json
    if os.path.exists("models/scaler.pkl"):
        try:
            scaler = joblib.load("models/scaler.pkl")
            if hasattr(scaler, "feature_names_in_"):
                feat = list(scaler.feature_names_in_)
                print(f"✅ Loaded feature list from scaler.feature_names_in_ ({len(feat)} features).")
                return feat, scaler
        except Exception as e:
            print(f"⚠️ Warning loading scaler for feature names: {e}")

    # fallback to stored feature list files
    for nm in ("models/feature_columns.pkl", "models/feature_columns.json", "models/feature_list.pkl", "models/features.pkl"):
        if os.path.exists(nm):
            try:
                if nm.endswith(".pkl"):
                    feat = joblib.load(nm)
                else:
                    with open(nm, "r") as f:
                        feat = json.load(f)
                feat = list(feat)
                print(f"✅ Loaded feature list from {nm} ({len(feat)} features).")
                # load scaler separately
                scaler = None
                if os.path.exists("models/scaler.pkl"):
                    scaler = joblib.load("models/scaler.pkl")
                return feat, scaler
            except Exception as e:
                print(f"⚠️ Error loading {nm}: {e}")

    raise FileNotFoundError("❌ Could not find scaler.feature_names_in_ or models/feature_columns.pkl/json. Ensure models/scaler.pkl and feature list exist in models/.")

def safe_read_csv(path):
    # read as text first (to preserve headers), then coerce
    try:
        df = pd.read_csv(path, low_memory=False, on_bad_lines="skip")
        return df
    except Exception as e:
        print(f"⚠️ First read failed ({e}), retrying with engine='python' and on_bad_lines='skip'...")
        df = pd.read_csv(path, low_memory=False, on_bad_lines="skip", engine="python")
        return df

def choose_output_path(input_path, provided_out=None):
    if provided_out:
        return provided_out
    base = os.path.basename(input_path)
    if "sample" in base.lower():
        return "data/sample_preprocessed.csv"
    if "test" in base.lower():
        return "data/test_preprocessed.csv"
    name = os.path.splitext(base)[0]
    return f"data/{name}_preprocessed.csv"

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/10_preprocess_sample.py <input_csv> [output_csv]")
        sys.exit(1)

    input_csv = sys.argv[1]
    output_csv = sys.argv[2] if len(sys.argv) >= 3 else None

    if not os.path.exists(input_csv):
        print(f"❌ Input file not found: {input_csv}")
        sys.exit(1)

    # load feature list and scaler (scaler optional)
    feature_list, scaler = load_feature_list_from_files()
    n_features = len(feature_list)

    print(f"📂 Loading raw sample from {input_csv}")
    df = safe_read_csv(input_csv)
    print(f"📊 Raw loaded shape: {df.shape}")

    # Fix column index / duplicate columns: keep first occurrence
    # Normalize column names to strings stripped
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        print("⚠️ Duplicate column labels detected — keeping first occurrence and dropping duplicates.")
        df = df.loc[:, ~df.columns.duplicated()]

    # If 'label' or known label names appear, keep them out of features for now.
    # We'll only produce feature columns matching training features.
    # Align: add missing features, drop extras
    missing = [c for c in feature_list if c not in df.columns]
    extra = [c for c in df.columns if c not in feature_list]

    if missing:
        print(f"⚠️ Adding {len(missing)} missing columns with zeros (first 10 shown): {missing[:10]}")
        for c in missing:
            df[c] = 0

    if extra:
        # drop extras (but keep label column if present in extras? we assume feature list is only features)
        # If label present and included in training features, it won't be in extra list.
        print(f"⚠️ Dropping {len(extra)} extra columns not in training (first 10 shown): {extra[:10]}")
        df = df.drop(columns=extra)

    # Reorder to training feature order
    df = df[feature_list]  # this will fail only if feature_list entries missing; we already added missing

    # Convert all feature columns to numeric (coerce non-numeric -> NaN -> fill 0)
    print("🔢 Converting feature columns to numeric (non-numeric -> NaN -> 0).")
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Now scale using scaler
    if scaler is None:
        # try load scaler now
        if os.path.exists("models/scaler.pkl"):
            scaler = joblib.load("models/scaler.pkl")
        else:
            print("⚠️ No scaler available (models/scaler.pkl missing). Saving numeric, unscaled file.")
            out_path = choose_output_path(input_csv, output_csv)
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            df.to_csv(out_path, index=False)
            print(f"✅ Saved numeric (but unscaled) features to {out_path}")
            sys.exit(0)

    # ensure shapes match
    if df.shape[1] != n_features:
        raise ValueError(f"❌ After alignment we have {df.shape[1]} columns but training expected {n_features}.")

    print("⚖️ Scaling features with saved scaler (transforming numeric matrix).")
    try:
        X_scaled = scaler.transform(df.values)  # use values to avoid pandas feature-name strict checking
    except Exception as e:
        print(f"⚠️ scaler.transform failed with pandas DataFrame; retrying with cast to float then transform on numpy array. Error: {e}")
        X_scaled = scaler.transform(df.values.astype(float))

    scaled_df = pd.DataFrame(X_scaled, columns=feature_list)

    out_path = choose_output_path(input_csv, output_csv)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    scaled_df.to_csv(out_path, index=False)
    print(f"✅ Preprocessed sample saved at {out_path} (shape: {scaled_df.shape})")

if __name__ == "__main__":
    main()
