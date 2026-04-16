# preprocess.py (Excel version)
import pandas as pd
import os

FN = "FA-KES-Dataset.xlsx"   # Excel file
OUT = "news_clean.csv"

# If user saved it without extension, try detecting it
if not os.path.exists(FN):
    # try to find file with similar name
    candidates = [f for f in os.listdir() if f.lower().startswith("fa-kes") and f.lower().endswith(".xlsx")]
    if candidates:
        FN = candidates[0]
    else:
        raise SystemExit(f"ERROR: Could not find Excel file FA-KES-Dataset.xlsx in {os.getcwd()}")

print(f"Loading Excel file: {FN}")
df = pd.read_excel(FN, engine="openpyxl")

print("Columns:", list(df.columns))
print("Shape before:", df.shape)

# Identify text columns
title_col = "article_title" if "article_title" in df.columns else None
content_col = "article_content" if "article_content" in df.columns else None
label_col = "labels" if "labels" in df.columns else None

def safe(x):
    return "" if pd.isna(x) else str(x)

# Create text field
df["text"] = df.apply(
    lambda r: (safe(r.get(title_col, "")) + " " + safe(r.get(content_col, ""))).strip(),
    axis=1
)

if label_col:
    df["label"] = df[label_col].astype(int)
else:
    raise SystemExit("ERROR: No 'labels' column found in Excel file.")

# Remove empty rows
before = df.shape[0]
df = df[df["text"].str.strip().astype(bool)]
after = df.shape[0]

print(f"Dropped {before - after} empty rows.")
print("Final shape:", df.shape)

# Keep only the needed columns
out_df = df[["text", "label"]]
out_df.to_csv(OUT, index=False)

print(f"Saved cleaned dataset to {OUT}")
print("Label counts:\n", out_df["label"].value_counts())
