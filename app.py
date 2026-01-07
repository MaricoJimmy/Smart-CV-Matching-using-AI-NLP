from flask import Flask, render_template, request, jsonify
import os
import pickle
import logging

import numpy as np
import pandas as pd
import cv2
import pytesseract
import requests

from werkzeug.utils import secure_filename
from sentence_transformers import SentenceTransformer
from apscheduler.schedulers.background import BackgroundScheduler
import faiss

from ner_utils import extract_ner_fields


# BASE DIR & PATHS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FRONTEND_DIR = os.path.join(BASE_DIR, "group-project-frontend")
STATIC_DIR = os.path.join(FRONTEND_DIR, "assets")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
VECTOR_DB = os.path.join(BASE_DIR, "vector_db")
MODEL_DIR = os.path.join(BASE_DIR, "models", "ranking_model")

HF_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CV_CACHE_FILE = os.path.join(VECTOR_DB, "cv_embeddings.pkl")
JOB_INDEX_FILE = os.path.join(VECTOR_DB, "job.index")
JOB_VECTORS_FILE = os.path.join(VECTOR_DB, "job_vectors.npy")
JOB_META_FILE = os.path.join(VECTOR_DB, "job_meta.pkl")
JOB_META_CSV = os.path.join(VECTOR_DB, "job_mapping.csv")

REMOTE_JOBS_CSV = os.path.join(BASE_DIR, "remote_jobs.csv")
FETCH_INTERVAL_HOURS = 24

ALPHA, BETA = 0.7, 0.3

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_DB, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# APP INIT

app = Flask(
    __name__,
    template_folder=FRONTEND_DIR,
    static_folder=STATIC_DIR,
    static_url_path="/assets",
)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

logging.basicConfig(
    filename="cv_matching.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# LOAD MODEL

MODEL_BIN = os.path.join(MODEL_DIR, "pytorch_model.bin")

if os.path.exists(MODEL_BIN):
    ranking_model = SentenceTransformer(MODEL_DIR)
else:
    ranking_model = SentenceTransformer(HF_MODEL)
    ranking_model.save(MODEL_DIR)


# LOAD JOB DATA

if not os.path.exists(JOB_META_CSV):
    raise FileNotFoundError("Missing job_mapping.csv in vector_db folder!")

job_df = pd.read_csv(JOB_META_CSV)


def normalize_column(df, possible_names, fallback):
    for name in possible_names:
        if name in df.columns:
            return df[name].fillna(fallback).astype(str)
    return pd.Series([fallback] * len(df))


job_df["Job Title"] = normalize_column(
    job_df, ["Job Title", "Job", "Title"], "Unknown"
)
job_df["Company"] = normalize_column(
    job_df, ["Company", "Employer"], "Unknown"
)
job_df["Location"] = normalize_column(
    job_df, ["Location", "City"], "Unknown"
)
job_df["Salary"] = normalize_column(
    job_df, ["Salary", "Pay"], "N/A"
)
job_df["Skills"] = normalize_column(
    job_df, ["Skills", "Required Skills"], ""
)

text_col = next(
    (
        c
        for c in ["job_text", "description", "Job Description", "desc"]
        if c in job_df.columns
    ),
    None,
)

if text_col is None:
    job_df["description"] = ""
    text_col = "description"


# JOB EMBEDDINGS

if os.path.exists(JOB_VECTORS_FILE) and os.path.exists(JOB_META_FILE):
    job_vectors = np.load(JOB_VECTORS_FILE)
    with open(JOB_META_FILE, "rb") as f:
        job_meta = pickle.load(f)
else:
    job_texts = job_df[text_col].astype(str).tolist()
    job_vectors = ranking_model.encode(
        job_texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    job_meta = job_df.to_dict(orient="records")

    np.save(JOB_VECTORS_FILE, job_vectors)
    with open(JOB_META_FILE, "wb") as f:
        pickle.dump(job_meta, f)


# FAISS INDEX

dim = job_vectors.shape[1]

if os.path.exists(JOB_INDEX_FILE):
    index = faiss.read_index(JOB_INDEX_FILE)
else:
    index = faiss.IndexHNSWFlat(dim, 32)
    index.add(job_vectors)
    faiss.write_index(index, JOB_INDEX_FILE)


# UTILS

def read_file(path: str) -> str:
    try:
        if path.endswith(".txt"):
            return open(path, encoding="utf-8", errors="ignore").read()

        if path.endswith(".pdf"):
            import pdfplumber

            text = ""
            with pdfplumber.open(path) as pdf:
                for p in pdf.pages:
                    text += p.extract_text() or ""
            return text

        if path.endswith(".docx"):
            import docx

            doc = docx.Document(path)
            return "\n".join(p.text for p in doc.paragraphs)

        if path.endswith((".png", ".jpg", ".jpeg")):
            img = cv2.imread(path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return pytesseract.image_to_string(gray)

    except Exception:
        return ""

    return ""


def find_top_jobs(cv_vector, k=5):
    q = cv_vector.reshape(1, -1).astype("float32")
    _, I = index.search(q, k)

    results = []
    for idx in I[0]:
        meta = job_meta[idx]
        results.append(
            {
                "idx": int(idx),
                "Company": meta.get("Company", "Unknown"),
                "Job": meta.get("Job Title", "Unknown"),
                "location": meta.get("Location", "Unknown"),
                "salary": meta.get("Salary", "N/A"),
                "skills": [
                    s.strip()
                    for s in meta.get("Skills", "").split(",")
                    if s.strip()
                ],
                "description": meta.get(text_col, "No description"),
            }
        )
    return results


def save_cv_cache(name, vector):
    cache = {}
    if os.path.exists(CV_CACHE_FILE):
        with open(CV_CACHE_FILE, "rb") as f:
            cache = pickle.load(f)

    cache[name] = vector

    with open(CV_CACHE_FILE, "wb") as f:
        pickle.dump(cache, f)

# REMOTE JOB FETCH

def fetch_remote_jobs():
    try:
        r = requests.get(
            "https://remotive.com/api/remote-jobs",
            timeout=10,
        )
        jobs = r.json().get("jobs", [])
        pd.DataFrame(jobs).to_csv(
            REMOTE_JOBS_CSV, index=False
        )
    except Exception:
        pass


scheduler = BackgroundScheduler(daemon=True)
scheduler.add_job(
    fetch_remote_jobs,
    "interval",
    hours=FETCH_INTERVAL_HOURS,
)
scheduler.start()


# ROUTES – PAGES

@app.route("/")
def dashboard():
    return render_template("index.html")


@app.route("/news")
def news_page():
    return render_template("news.html")


@app.route("/upload")
def upload_page():
    return render_template("upload.html")


@app.route("/candidate")
def candidate_page():
    return render_template("candidate.html")


@app.route("/jobs")
def job_page():
    return render_template("jobs.html")


@app.route("/score")
def score_page():
    return render_template("score.html")


# ROUTES – API

@app.route("/api/upload", methods=["POST"])
def api_upload():
    file = request.files.get("cv_file")
    if not file:
        return jsonify({"error": "No file"}), 400

    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    text = read_file(path)
    if not text.strip():
        return jsonify({"error": "Empty CV"}), 400

    raw = extract_ner_fields(text)

    candidate = {
        "name": raw.get("name")
        or raw.get("Name")
        or raw.get("full_name")
        or "Unknown",
        "email": raw.get("email")
        or raw.get("EMAIL")
        or raw.get("Email")
        or "Unknown",
        "phone": raw.get("phone")
        or raw.get("phone_number")
        or raw.get("Phone")
        or "Unknown",
        "skills": raw.get("skills")
        or raw.get("Skills")
        or [],
    }

    cv_vector = ranking_model.encode(
        text, normalize_embeddings=True
    ).astype("float32")

    save_cv_cache(filename, cv_vector)

    matches = find_top_jobs(cv_vector)
    results = []

    for m in matches:
        sim = float(np.dot(job_vectors[m["idx"]], cv_vector))
        score = (
            ALPHA * sim
            + BETA * np.random.uniform(0.6, 0.95)
        ) * 100

        results.append(
            {
                "Company": m["Company"],
                "Job": m["Job"],
                "Score": round(score, 2),
                "idx": m["idx"],
            }
        )

    return jsonify(
        {
            "candidate": candidate,
            "recommendations": sorted(
                results,
                key=lambda x: x["Score"],
                reverse=True,
            ),
        }
    )


@app.route("/status")
def status():
    return jsonify({"status": "ok"})


# JOB DETAILS API

@app.route("/job_detail/<int:idx>")
def job_detail(idx):
    if idx < 0 or idx >= len(job_meta):
        return jsonify({"error": "Job not found"}), 404

    meta = job_meta[idx]

    return jsonify(
        {
            "job_title": meta.get(
                "Job Title", f"Job {idx}"
            ),
            "company": meta.get("Company", "Unknown"),
            "location": meta.get("Location", "Unknown"),
            "salary": meta.get("Salary", "N/A"),
            "skills": [
                s.strip()
                for s in meta.get("Skills", "").split(",")
                if s.strip()
            ],
            "description": meta.get(
                text_col, "No description"
            ),
        }
    )


# MAIN

if __name__ == "__main__":
    app.run(debug=True, port=5000)
