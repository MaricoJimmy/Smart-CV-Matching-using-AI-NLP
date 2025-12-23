import pandas as pd
import re
from collections import Counter

RAW_PATH = "datasets/job_dataset/job_descriptions.csv"
CLEAN_PATH = "datasets/processed/clean_jobs.csv"

OUT_ALL_SKILLS = "datasets/processed/job_all_skills_cleaned.csv"
OUT_TOP_SKILLS = "datasets/processed/job_top_skills.csv"
OUT_TOP_KEYWORDS = "datasets/processed/job_top_keywords.csv"

BAD_TOKENS = {
    "eg", "e.g", "e.g.", "etc", "etc.", "example", "examples",
    "skills", "skill", "tools", "tool", "technology", "technologies",
}

SENTENCE_HINTS = {
    "responsible", "responsibilities", "ability", "abilities", "required",
    "requirement", "requirements", "experience", "knowledge", "proficiency",
    "strong", "excellent", "good", "must", "should", "including", "include",
    "and/or",
}

def normalize_chunk(s):
    s = s.lower().strip()
    s = re.sub(r"[\t\r]+", " ", s)
    s = re.sub(r"[^a-z0-9\+\#\.\- ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .,-")
    if not s:
        return ""
    if s in BAD_TOKENS:
        return ""
    s = re.sub(r"\b(e\.g\.|eg|etc)\b$", "", s).strip(" .,-")
    return s

def looks_like_sentence(s):
    if len(s) > 45:
        return True
    words = s.split()
    if len(words) > 6:
        return True
    if any(w in SENTENCE_HINTS for w in words):
        return True
    if s.count(" ") >= 6:
        return True
    return False

def split_skills_field(text):
    if pd.isna(text):
        return []
    t = str(text)
    for ch in ["•", "|", "/", ";", "\n", "\r"]:
        t = t.replace(ch, ",")
    parts = [p.strip() for p in t.split(",") if p.strip()]
    final = []
    for p in parts:
        p = normalize_chunk(p)
        if not p:
            continue
        if " and " in p and len(p.split()) <= 6:
            subs = [normalize_chunk(x) for x in p.split(" and ")]
        else:
            subs = [p]
        for sp in subs:
            sp = normalize_chunk(sp)
            if not sp:
                continue
            if looks_like_sentence(sp):
                continue
            wc = len(sp.split())
            if wc < 1 or wc > 5:
                continue
            if re.fullmatch(r"\d+", sp):
                continue
            final.append(sp)
    return final

raw_df = pd.read_csv(RAW_PATH)
clean_df = pd.read_csv(CLEAN_PATH)

raw_df["skills"] = raw_df.get("skills", "").fillna("")

all_skills = []
for s in raw_df["skills"]:
    all_skills.extend(split_skills_field(s))

skill_freq = Counter(all_skills)

all_skill_df = pd.DataFrame(
    sorted(skill_freq.items(), key=lambda x: x[1], reverse=True),
    columns=["skill", "frequency"]
)
all_skill_df.to_csv(OUT_ALL_SKILLS, index=False)

top_skill_df = all_skill_df.head(50)
top_skill_df.to_csv(OUT_TOP_SKILLS, index=False)

clean_df["job_text"] = clean_df["job_text"].fillna("")
words = " ".join(clean_df["job_text"]).split()
keyword_freq = Counter(words)

keyword_df = pd.DataFrame(
    keyword_freq.most_common(50),
    columns=["keyword", "frequency"]
)
keyword_df.to_csv(OUT_TOP_KEYWORDS, index=False)

print(f"Total jobs: {len(clean_df)}")
print(f"Unique skills: {len(skill_freq)}")