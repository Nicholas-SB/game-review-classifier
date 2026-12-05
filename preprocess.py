import re, unicodedata
import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 42

def normalize(text):
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())

def tidy(df):  # drop empty and duplicate reviews
    df = df[df.review.str.strip() != ""]
    return df[~df.review.apply(normalize).duplicated()].copy()

def split(text):  # split into sentences/lines
    return re.split(r"(?<=[.!?])\s+|\n", text)

def is_english(text):
    letters = [c for c in text if c.isalpha()]
    if not letters: return True
    if sum("LATIN" in unicodedata.name(c, "") for c in letters) / len(letters) < 0.8: return False
    if len(letters) < 4: return True
    try:
        top = detect_langs(text)[0]
        return top.lang == "en" or top.prob < 0.80
    except LangDetectException:
        return True

# Unwanted patterns: BBCode, URLs, cat copypasta, cat art
junk = r"(?i)\[/?(?:b|i|u|h[1-3]|spoiler|strike|url|list|olist|quote|code|table|tr|th|td|noparse|hr|img|\*)(?:=[^\]]*)?/?\]|(?:https?://|www\.)[^\s\[\]]+|(?:here\s+)?i will leave (?:the|this|a) cat\b[^\n]*?(?:＼二つ|(?=\n)|$)|＞\s*フ[\s\S]*?＼二つ"

# 1. Load, remove junk, drop empty and duplicate reviews
df = pd.read_csv("steam_muck_review.csv")
df["review"] = df.review.fillna("").astype(str).str.replace(junk, " ", regex=True).str.strip()
df = tidy(df)

# 2. Keep English reviews only
df = df[df.review.apply(is_english)].copy()

# 3. Remove ASCII-art lines
df["review"] = df.review.apply(lambda t: "\n".join(
    l for l in t.splitlines()
    if len(l.strip()) < 6 or sum(c.isalnum() for c in l) / len(l) >= 0.35))

# 4. Remove checklists and copypasta (sentences found in 5+ reviews)
checklist = df.review.apply(lambda t: len(re.findall(r"\[\s*[xXvV ]\s*\]|[☐☑☒✓✔□■]", t)) >= 3
                            or bool(re.search(r"(?i)\{\s*(graphics|sound|gameplay|story|music)\s*\}.*[☐☑☒✓✔□■]", t, re.S)))
df = df[~checklist].copy()
counts = df.review.apply(lambda t: {normalize(s) for s in split(t)}).explode().value_counts()
copied = {s for s, n in counts.items() if n >= 5 and len(s) >= 30}
df["review"] = df.review.apply(lambda t: " ".join(s for s in split(t) if normalize(s) not in copied))

# 5. Remove one-word reviews, then final cleanup
df["review"] = df.review.str.replace(r"\s+", " ", regex=True).str.strip()
df = df[df.review.str.count(r"[^\W\d_]+(?:['’][^\W\d_]+)*") > 1]
df = tidy(df)
df.to_csv("steam_muck_review_preprocessed.csv", index=False)
print(f"Saved {len(df)} reviews")