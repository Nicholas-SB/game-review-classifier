
import pandas as pd
import re
from collections import defaultdict
from langdetect import detect, LangDetectException, DetectorFactory

DetectorFactory.seed = 42

df = pd.read_csv("steam_muck_review.csv")

# 1. Remove Empty Reviews
df["review"] = df["review"].fillna("").astype(str).str.strip()
df = df[df["review"] != ""].copy()

# 2. Remove Duplicate Reviews
df["normalized"] = df["review"].str.lower().str.replace(r"\s+", " ", regex=True)
df = df.drop_duplicates(subset="normalized").drop(columns="normalized")

# 3. Remove Non-English Reviews
def is_english(text):
    try: return len(text) < 20 or len(re.findall(r"[A-Za-z]+", text)) < 4 or detect(text) == "en"
    except LangDetectException: return True

df = df[df["review"].apply(is_english)].copy()

# 4. Remove ASCII Art
def clean_ascii(text):
    return "\n".join(line for line in text.splitlines() if len(line) < 8 or sum(c.isalnum() for c in line) / len(line) >= 0.35).strip()

df["review"] = df["review"].apply(clean_ascii)
df = df[df["review"] != ""].copy()

# 5. Remove Copypasta
def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", "", text.lower())).strip()

patterns = defaultdict(set)
for i, review in df["review"].items():
    for p in re.split(r"\n+", review):
        for s in [p] + re.split(r"(?<=[.!?])\s+", p):
            key = normalize(s)
            if len(key) >= 20: patterns[key].add(i)

copypasta = {k for k, ids in patterns.items() if len(ids) >= 5}

def remove_copypasta(text):
    return "\n".join(
        " ".join(s for s in re.split(r"(?<=[.!?])\s+", p) if normalize(s) not in copypasta)
        for p in re.split(r"\n+", text) if normalize(p) not in copypasta
    ).strip()

df["review"] = df["review"].apply(remove_copypasta)
df = df[df["review"] != ""].copy()

# 6. Remove One-Word Reviews
df = df[df["review"].apply(
    lambda x: len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", x)) > 1
)].copy()

# Save Preprocessed Dataset
df["review"] = df["review"].str.replace(r"\s+", " ", regex=True).str.strip()
df.to_csv("steam_muck_review_preprocessed.csv", index=False)
