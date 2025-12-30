from flask import Flask, render_template, request, jsonify
import os, pickle, logging
import numpy as np
import pandas as pd
import cv2
import pytesseract
import requests
from datetime import datetime
from werkzeug.utils import secure_filename
from sentence_transformers import SentenceTransformer
from apscheduler.schedulers.background import BackgroundScheduler
import faiss

from ner_utils import extract_ner_fields


# CONFIG


UPLOAD_FOLDER = "uploads"
VECTOR_DB = "vector_db"
MODEL_DIR = "models/ranking_model"
HF_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_DB, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

CV_CACHE_FILE = f"{VECTOR_DB}/cv_embeddings.pkl"
JOB_INDEX_FILE = f"{VECTOR_DB}/job.index"
JOB_VECTORS_FILE = f"{VECTOR_DB}/job_vectors.npy"
JOB_META_FILE = f"{VECTOR_DB}/job_meta.pkl"
JOB_META_CSV = f"{VECTOR_DB}/job_mapping.csv"

REMOTE_JOBS_CSV = "remote_jobs.csv"
FETCH_INTERVAL_HOURS = 24

ALPHA, BETA = 0.7, 0.3


# APP INIT


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

logging.basicConfig(
    filename="cv_matching.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# LOAD SENTENCE TRANSFORMER (SAFE)


MODEL_BIN = os.path.join(MODEL_DIR, "pytorch_model.bin")

try:
    if os.path.exists(MODEL_BIN):
        ranking_model = SentenceTransformer(MODEL_DIR)
        print(" Loaded local model:", MODEL_DIR)
    else:
        print("⬇ Downloading model from HuggingFace...")
        ranking_model = SentenceTransformer(HF_MODEL)
        ranking_model.save(MODEL_DIR)
        print(" Model downloaded & saved to:", MODEL_DIR)
except Exception as e:
    raise RuntimeError(f"Cannot load SentenceTransformer: {e}")


# LOAD JOB DATA


if not os.path.exists(JOB_META_CSV):
    raise FileNotFoundError(" Thiếu file job_mapping.csv trong vector_db/")

job_df = pd.read_csv(JOB_META_CSV)

text_col = next(
    (c for c in ["job_text", "description", "Job Description", "desc"] if c in job_df.columns),
    job_df.columns[0]
)


# JOB EMBEDDINGS


if os.path.exists(JOB_VECTORS_FILE) and os.path.exists(JOB_META_FILE):
    job_vectors = np.load(JOB_VECTORS_FILE)
    with open(JOB_META_FILE, "rb") as f:
        job_meta = pickle.load(f)
else:
    job_texts = job_df[text_col].astype(str).fillna("").tolist()
    job_vectors = ranking_model.encode(
        job_texts,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype("float32")

    job_meta = job_df.to_dict(orient="records")

    np.save(JOB_VECTORS_FILE, job_vectors)
    with open(JOB_META_FILE, "wb") as f:
        pickle.dump(job_meta, f)

    print(" Job embeddings created")


# FAISS INDEX


dim = job_vectors.shape[1]

if os.path.exists(JOB_INDEX_FILE):
    index = faiss.read_index(JOB_INDEX_FILE)
else:
    index = faiss.IndexHNSWFlat(dim, 32)
    index.add(job_vectors)
    faiss.write_index(index, JOB_INDEX_FILE)

print(" FAISS index ready")


# UTILS


def read_file(path: str) -> str:
    try:
        if path.endswith(".txt"):
            return open(path, encoding="utf-8", errors="ignore").read()

        if path.endswith(".pdf"):
            import pdfplumber
            text = ""
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() or ""
            return text

        if path.endswith(".docx"):
            import docx
            doc = docx.Document(path)
            return "\n".join(p.text for p in doc.paragraphs)

        if path.endswith((".png", ".jpg", ".jpeg")):
            img = cv2.imread(path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return pytesseract.image_to_string(gray)

    except Exception as e:
        logging.warning(f"Read file error {path}: {e}")

    return ""

def find_top_jobs(cv_vector, top_k=5):
    q = cv_vector.reshape(1, -1).astype("float32")
    _, I = index.search(q, top_k)

    results = []
    for idx in I[0]:
        meta = job_meta[idx]
        results.append({
            "job_idx": int(idx),
            "Company": meta.get("Company", "N/A"),
            "Job": meta.get("Job Title", f"Job {idx}"),
            "Description": meta.get(text_col, "")
        })
    return results

def save_cv_to_cache(name, vector):
    cache = {}
    if os.path.exists(CV_CACHE_FILE):
        with open(CV_CACHE_FILE, "rb") as f:
            cache = pickle.load(f)

    cache[name] = vector.astype("float32")

    with open(CV_CACHE_FILE, "wb") as f:
        pickle.dump(cache, f)

# REMOTE JOB FETCH


def fetch_remote_jobs():
    try:
        print(f"[{datetime.now()}] Fetching remote jobs...")
        r = requests.get("https://remotive.com/api/remote-jobs", timeout=15)
        r.raise_for_status()

        jobs = r.json().get("jobs", [])
        df = pd.DataFrame([{
            "job_title": j["title"],
            "company": j["company_name"],
            "date_posted": j["publication_date"]
        } for j in jobs])

        df.to_csv(REMOTE_JOBS_CSV, index=False)
        print("Remote jobs saved")

    except Exception as e:
        logging.error(f"Fetch remote jobs failed: {e}")

scheduler = BackgroundScheduler(daemon=True)
scheduler.add_job(fetch_remote_jobs, "interval", hours=FETCH_INTERVAL_HOURS)
scheduler.start()


# ROUTES


@app.route("/")
def home():
    return render_template("candidate.html")

@app.route("/upload", methods=["POST"])
def upload_cv():
    try:
        file = request.files.get("cv_file")
        if not file:
            return jsonify({"error": "No file"}), 400

        filename = secure_filename(file.filename)
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        text = read_file(path)
        if not text.strip():
            return jsonify({"error": "Empty CV"}), 400

        ner = extract_ner_fields(text)

        cv_vector = ranking_model.encode(
            text,
            normalize_embeddings=True
        ).astype("float32")

        save_cv_to_cache(filename, cv_vector)

        matches = find_top_jobs(cv_vector)

        results = []
        for m in matches:
            sim = float(np.dot(job_vectors[m["job_idx"]], cv_vector))
            skill = np.random.randint(60, 95)
            score = (ALPHA * sim + BETA * (skill / 100)) * 100

            results.append({
                "Company": m["Company"],
                "Job": m["Job"],
                "Final_Score": f"{score:.2f}%"
            })

        return jsonify({
            "ner": ner,
            "recommendations": sorted(
                results,
                key=lambda x: float(x["Final_Score"][:-1]),
                reverse=True
            )
        })

    except Exception as e:
        logging.exception("Upload error")
        return jsonify({"error": str(e)}), 500

@app.route("/status")
def status():
    return jsonify({"status": "ok"})


# MAIN


if __name__ == "__main__":
    app.run(debug=True, port=5000)
