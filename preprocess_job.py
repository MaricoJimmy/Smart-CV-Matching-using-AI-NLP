import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")

INPUT_PATH = "datasets/job_dataset/job_descriptions.csv"
OUTPUT_PATH = "datasets/processed/clean_jobs.csv"

MAX_JOBS = 10000

df = pd.read_csv(INPUT_PATH)

text_columns = [
    "Job Title",
    "Job Description",
    "skills",
    "Responsibilities",
    "Qualifications"
]

df = df[text_columns].fillna("")

df["job_text"] = df[text_columns].agg(" ".join, axis=1)

stop_words = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = " ".join(w for w in text.split() if w not in stop_words)
    return text

df["job_text"] = df["job_text"].apply(clean_text)

df = df[df["job_text"].str.strip() != ""]

df = df.sample(
    n=min(MAX_JOBS, len(df)),
    random_state=42
)

clean_df = df[["job_text"]].reset_index(drop=True)

clean_df.to_csv(OUTPUT_PATH, index=False)

print(f"Saved cleaned job data to {OUTPUT_PATH}")
print(f"Total jobs after cleaning: {len(clean_df)}")
print(f"Max jobs limit: {MAX_JOBS}")
