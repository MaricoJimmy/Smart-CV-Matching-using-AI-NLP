import pandas as pd
from collections import Counter

df = pd.read_csv("datasets/processed/clean_resumes.csv")

text_col = None
for c in df.columns:
    if "resume" in c.lower() or "text" in c.lower() or "cv" in c.lower():
        text_col = c
        break

if text_col is None:
    raise ValueError(f"Cannot find resume text column. Columns: {list(df.columns)}")

df[text_col] = df[text_col].fillna("").astype(str)

words = " ".join(df[text_col]).split()
freq = Counter(words)

out = pd.DataFrame(freq.most_common(50), columns=["keyword", "frequency"])
out.to_csv("datasets/processed/resume_top_keywords.csv", index=False)

print(f"Total resumes: {len(df)}")
print(f"Used column: {text_col}")
print("Saved: datasets/processed/resume_top_keywords.csv")
