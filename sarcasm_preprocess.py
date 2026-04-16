# sarcasm_preprocess.py
import pandas as pd
import os

IN_FILE = "sarcasm_headlines_dataset.csv"
OUT_FILE = "sarcasm_clean.csv"

if not os.path.exists(IN_FILE):
    raise SystemExit(f"{IN_FILE} not found in project folder")

df = pd.read_csv(IN_FILE)

print("Columns:", df.columns.tolist())
print("Original shape:", df.shape)

# Rename columns to standard format
if "headline" in df.columns and "label" in df.columns:
    df = df.rename(columns={
        "headline": "text"
    })
else:
    raise SystemExit("Expected columns 'headline' and 'label' not found")

# Remove empty rows
df = df[df["text"].notnull()]
df = df[df["text"].str.strip().astype(bool)]

# Ensure labels are integers
df["label"] = df["label"].astype(int)

print("After cleaning:", df.shape)
print("Label distribution:")
print(df["label"].value_counts())

# Keep only required columns
df = df[["text", "label"]]

df.to_csv(OUT_FILE, index=False)
print(f"Saved cleaned sarcasm dataset to {OUT_FILE}")
