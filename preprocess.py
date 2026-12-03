
import pandas as pd
import re
from collections import defaultdict
from langdetect import detect, LangDetectException, DetectorFactory

DetectorFactory.seed = 42

df = pd.read_csv("steam_muck_review.csv")

print("========== PREPROCESSING STARTED ==========")
print("Original reviews:", len(df))

original = len(df)

# 1. Empty Reviews
df["review"] = df["review"].fillna("").astype(str).str.strip()
before = len(df)
df = df[df["review"] != ""].copy()
print("\n1. Empty Reviews")
print("Remaining:", len(df))
print("Removed:", before - len(df))

# 2. Duplicate Reviews
before = len(df)
df["normalized"] = df["review"].str.lower().str.replace(r"\s+", " ", regex=True)
df = df.drop_duplicates(subset="normalized").drop(columns="normalized")
print("\n2. Duplicate Reviews")
print("Remaining:", len(df))
print("Removed:", before - len(df))

# 3. Non-English Reviews
def is_english(text):
    if len(text) < 20 or len(re.findall(r"[A-Za-z]+", text)) < 4:
        return True
    try:
        return detect(text) == "en"
    except LangDetectException:
        return True

before = len(df)
df = df[df["review"].apply(is_english)].copy()
print("\n3. Non-English Reviews")
print("Remaining:", len(df))
print("Removed:", before - len(df))

# 4. ASCII Art
def clean_ascii(text):
    return "\n".join(
        line for line in text.splitlines()
        if not (len(line) >= 8 and
                sum(c.isalnum() for c in line) / len(line) < 0.35)
    ).strip()

before = len(df)
df["review"] = df["review"].apply(clean_ascii)
df = df[df["review"] != ""].copy()
print("\n4. ASCII Art")
print("Remaining:", len(df))
print("Reviews emptied and removed:", before - len(df))

# 5. Copypasta
def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", "", text.lower())).strip()

patterns = defaultdict(set)

for i, review in df["review"].items():
    for paragraph in re.split(r"\n+", review):
        for unit in [paragraph] + re.split(r"(?<=[.!?])\s+", paragraph):
            key = normalize(unit)
            if len(key) >= 20:
                patterns[key].add(i)

copypasta = {key for key, ids in patterns.items() if len(ids) >= 5}

def remove_copypasta(text):
    result = []
    for paragraph in re.split(r"\n+", text):
        if normalize(paragraph) in copypasta:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        sentences = [s for s in sentences if normalize(s) not in copypasta]
        result.append(" ".join(sentences))
    return "\n".join(result).strip()

before = len(df)
original_reviews = df["review"].copy()
df["review"] = df["review"].apply(remove_copypasta)
changed = (df["review"] != original_reviews).sum()
df = df[df["review"] != ""].copy()

print("\n5. Copypasta")
print("Remaining:", len(df))
print("Reviews containing removed copypasta:", changed)
print("Reviews emptied and removed:", before - len(df))
print("Repeated text patterns identified:", len(copypasta))

# 6. One-Word Reviews
before = len(df)
df = df[df["review"].apply(
    lambda x: len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", x)) > 1
)].copy()

print("\n6. One-Word Reviews")
print("Remaining:", len(df))
print("Removed:", before - len(df))

# Save final dataset
df["review"] = df["review"].str.replace(r"\s+", " ", regex=True).str.strip()
df.to_csv("steam_muck_review_preprocessed.csv", index=False)

print("\n============================================")
print("Final reviews:", len(df))
print("Total reviews removed:", original - len(df))
print("\nFinal dataset saved as:")
print("steam_muck_review_preprocessed.csv")
print("\n========== PREPROCESSING COMPLETED ==========")

print("\n========== SAMPLE CLEANED REVIEWS ==========")
for i, row in enumerate(df.head(10).itertuples(index=False), 1):
    print(f"\nReview {i}:")
    print("Text:", row.review)
    print("Sentiment:", row.voted_up)
