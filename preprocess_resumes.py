import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")

input_path = "datasets/resume_dataset/Resume/resumes.csv" 
output_path = "datasets/processed/clean_resumes.csv"

df = pd.read_csv(input_path)

df = df[["ID", "Resume_str"]].copy()
df.columns = ["resume_id", "resume_text"]

stop_words = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = " ".join(w for w in text.split() if w not in stop_words)
    return text

df["resume_text"] = df["resume_text"].fillna("").apply(clean_text)
df = df[df["resume_text"].str.strip() != ""].reset_index(drop=True)

df.to_csv(output_path, index=False)

print(f"Saved: {output_path}")
print(f"Total resumes after cleaning: {len(df)}")
