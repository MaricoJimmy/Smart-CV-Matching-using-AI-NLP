import pandas as pd
from collections import Counter

df = pd.read_csv("datasets/processed/clean_resumes.csv")

if "resume_text" not in df.columns:
    raise ValueError(f"resume_text not found. Columns: {list(df.columns)}")

words = " ".join(df["resume_text"].astype(str)).split()
freq = Counter(words)

out = pd.DataFrame(freq.most_common(50), columns=["keyword", "frequency"])
out.to_csv("datasets/processed/resume_top_keywords.csv", index=False)

print(f"Total resumes: {len(df)}")
print("Saved: datasets/processed/resume_top_keywords.csv")
