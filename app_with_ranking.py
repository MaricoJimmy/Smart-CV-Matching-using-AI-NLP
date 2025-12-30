
from flask import Flask, render_template, request, jsonify
import os
import pickle
import numpy as np
import pandas as pd

# -------------------------
# Skill lexicon utilities
# -------------------------
def _load_skill_lexicon():
    """Load a skills lexicon from common dataset files. Returns a list[str] lowercased."""
    candidates = [
        os.path.join("datasets", "processed", "job_all_skills_cleaned.csv"),
        os.path.join("datasets", "processed", "job_top_skills.csv"),
        os.path.join("datasets", "job_all_skills_cleaned.csv"),
        os.path.join("datasets", "job_top_skills.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                # common column names
                for col in ["skill", "skills", "Skill", "Skills", "skill_name", "name"]:
                    if col in df.columns:
                        skills = df[col].astype(str).str.strip().str.lower()
                        skills = skills[skills.str.len() > 1].dropna().tolist()
                        # if frequency exists, keep most frequent to speed up
                        if "frequency" in df.columns:
                            df2 = df[[col, "frequency"]].copy()
                            df2[col] = df2[col].astype(str).str.strip().str.lower()
                            df2 = df2.dropna()
                            df2 = df2[df2[col].str.len() > 1]
                            df2 = df2.sort_values("frequency", ascending=False)
                            skills = df2[col].tolist()
                        # de-dup preserve order
                        seen=set()
                        out=[]
                        for s in skills:
                            if s not in seen:
                                seen.add(s); out.append(s)
                        return out[:800]  # cap for speed
            except Exception:
                continue
    return []

_SKILL_LEXICON = _load_skill_lexicon()

def _extract_skills_by_lexicon(text: str):
    """Extract skills by exact/word-boundary match using the loaded lexicon."""
    if not text:
        return []
    t = text.lower()
    found = []
    if not _SKILL_LEXICON:
        return found
    # quick filter to avoid scanning very long lexicon for very short texts
    for skill in _SKILL_LEXICON:
        if len(skill) <= 2:
            continue
        # word boundary for alnum skills; fallback to simple contains for symbols like 'c++'
        if re.match(r"^[a-z0-9][a-z0-9 .+#/-]*[a-z0-9]$", skill):
            pattern = r"\b" + re.escape(skill) + r"\b"
            if re.search(pattern, t):
                found.append(skill)
        else:
            if skill in t:
                found.append(skill)
    # de-dup preserve order
    seen=set(); out=[]
    for s in found:
        if s not in seen:
            seen.add(s); out.append(s)
    return out

def _attach_job_text_if_missing(job_meta: list):
    """If job_meta items don't contain job_text, attach it from datasets/processed/job_small.csv by row order."""
    need = any(("job_text" not in j) or (not str(j.get("job_text","")).strip()) for j in job_meta[:10])
    if not need:
        return job_meta
    candidates = [
        os.path.join("datasets", "processed", "job_small.csv"),
        os.path.join("datasets", "job_small.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            df = pd.read_csv(path, encoding="utf-8", engine="python")
            # choose the text column
            text_col = None
            for col in ["job_text", "text", "description", "job_description", "combined_text"]:
                if col in df.columns:
                    text_col = col
                    break
            if text_col is None:
                continue
            texts = df[text_col].astype(str).fillna("").tolist()
            if len(texts) != len(job_meta):
                # best-effort: match by min length
                n = min(len(texts), len(job_meta))
            else:
                n = len(job_meta)
            for i in range(n):
                if ("job_text" not in job_meta[i]) or (not str(job_meta[i].get("job_text","")).strip()):
                    job_meta[i]["job_text"] = texts[i]
            break
    return job_meta

def _infer_title_from_text(job_text: str, fallback: str = "Job"):
    if not job_text:
        return fallback
    # take first ~8 words and title-case
    words = re.findall(r"[A-Za-z][A-Za-z+/#-]*", job_text)[:8]
    if not words:
        return fallback
    title = " ".join(words)
    return title.title()
import re
try:
    import cv2
except Exception:
    cv2 = None
try:
    import pytesseract
except Exception:
    pytesseract = None
import logging
from sentence_transformers import SentenceTransformer
import faiss
from werkzeug.utils import secure_filename
from ner_utils import extract_ner_fields
from cv_matching import compute_similarity_scores, build_final_results
from job_ranking import rank_top_n

# CONFIG

UPLOAD_FOLDER = "./uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

CV_CACHE_FILE = "vector_db/cv_embeddings.pkl"
JOB_INDEX_FILE = "vector_db/job_index.hnsw"
JOB_VECTORS_FILE = "vector_db/job_vectors.npy"
JOB_META_FILE = "vector_db/job_meta.pkl"
JOB_META_CSV = "vector_db/job_mapping.csv"
RANKING_MODEL_DIR = "models/ranking_model"

ALPHA = 0.7  # semantic similarity weight
BETA = 0.3   # skill match weight

logging.basicConfig(
    filename="cv_matching.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# LOAD MODEL

ranking_model = (
    SentenceTransformer(RANKING_MODEL_DIR)
    if os.path.exists(RANKING_MODEL_DIR)
    else SentenceTransformer("all-MiniLM-L6-v2")
)
print(
    f"✅ Loaded embedding model: {RANKING_MODEL_DIR if os.path.exists(RANKING_MODEL_DIR) else 'base model'}"
)

# LOAD JOB DATA

if not os.path.exists(JOB_META_CSV):
    raise FileNotFoundError("Missing job_mapping.csv in vector_db/")

job_df = pd.read_csv(JOB_META_CSV)
text_col = next(
    (c for c in ["job_text", "Job Description", "description", "desc", "text"] if c in job_df.columns),
    job_df.columns[0],
)

# LOAD OR BUILD JOB VECTORS

if os.path.exists(JOB_VECTORS_FILE) and os.path.exists(JOB_META_FILE):
    job_vectors = np.load(JOB_VECTORS_FILE)
    with open(JOB_META_FILE, "rb") as f:
        job_meta = pickle.load(f)

    job_meta = _attach_job_text_if_missing(job_meta)
    print("✅ Loaded cached job vectors & metadata.")
else:
    job_texts = job_df[text_col].astype(str).fillna("").tolist()

    job_vectors = ranking_model.encode(
        job_texts,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    job_meta = job_df.to_dict(orient="records")

    np.save(JOB_VECTORS_FILE, job_vectors)
    with open(JOB_META_FILE, "wb") as f:
        pickle.dump(job_meta, f)

    print("💾 Saved job vectors.")

# Ensure dtype for FAISS
job_vectors = np.asarray(job_vectors, dtype="float32")


# FAISS INDEX

dim = job_vectors.shape[1]
if os.path.exists(JOB_INDEX_FILE):
    index = faiss.read_index(JOB_INDEX_FILE)
    print("✅ Loaded FAISS index.")
else:
    index = faiss.IndexHNSWFlat(dim, 32)
    index.hnsw.efConstruction = 40
    index.add(job_vectors)
    faiss.write_index(index, JOB_INDEX_FILE)
    print("✅ Saved FAISS index.")


# LOAD CV CACHE

cv_cache = {}
if os.path.exists(CV_CACHE_FILE):
    with open(CV_CACHE_FILE, "rb") as f:
        try:
            cv_cache = pickle.load(f)
        except Exception:
            cv_cache = {}

# READ FILE

def read_file(file_path):
    ext = file_path.lower()
    try:
        if ext.endswith(".txt"):
            return open(file_path, encoding="utf-8").read()
        elif ext.endswith(".pdf"):
            from PyPDF2 import PdfReader

            return "".join(p.extract_text() or "" for p in PdfReader(file_path).pages)
        elif ext.endswith(".docx"):
            import docx

            return "\n".join(p.text for p in docx.Document(file_path).paragraphs)
        elif ext.endswith((".png", ".jpg", ".jpeg")):
            img = cv2.imread(file_path)
            if img is None:
                return ""
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            return pytesseract.image_to_string(thresh)
    except Exception as e:
        logging.warning(f"Error reading {file_path}: {e}")
    return ""


# FIND TOP JOBS

def find_top_jobs(cv_vector, top_k=10):
    # cv_vector expected to be normalized unit vector with dtype float32
    q = np.asarray(cv_vector).reshape(1, -1).astype("float32")
    D, I = index.search(q, top_k)
    results = []
    seen = set()
    for idx in I[0]:
        meta = job_meta[idx]
        job_file = meta.get("Job Title") or meta.get("job_file") or f"job_{idx}"
        if job_file in seen:
            continue
        seen.add(job_file)
        results.append(
            {
                "job_idx": int(idx),
                "job_file": job_file,
                "company": meta.get("Company") or meta.get("Company Name") or "Không rõ",
                "job_text": meta.get(text_col, ""),
            }
        )
        if len(results) >= top_k:
            break
    return results

# ROUTES

@app.route("/")
def index_route():
    return render_template("upload.html")


@app.route("/upload", methods=["POST"])
def upload_route():
    try:
        if "cv_file" not in request.files:
            return jsonify({"error": "Không có file."}), 400

        file = request.files["cv_file"]
        if file.filename == "":
            return jsonify({"error": "Tên file trống."}), 400

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        text = read_file(file_path)
        if not text.strip():
            return jsonify({"error": "Không đọc được nội dung CV."}), 400

        ner = extract_ner_fields(text)
        logging.info(f"Uploaded CV: {filename}, NER: {ner}")


        # ENCODE CV (normalize embeddings)

        if filename in cv_cache:
            vector = cv_cache[filename]
            vector = np.asarray(vector, dtype="float32")
        else:
            vec = ranking_model.encode(text, normalize_embeddings=True)
            vector = np.asarray(vec, dtype="float32")
            # safe-check norm
            norm = np.linalg.norm(vector)
            if norm == 0 or np.isnan(norm):
                logging.warning(f"CV embedding norm is {norm} for file {filename}")
            cv_cache[filename] = vector
            with open(CV_CACHE_FILE, "wb") as f:
                pickle.dump(cv_cache, f)


        # FIND TOP JOBS (FAISS)
 
        top_jobs = find_top_jobs(vector, top_k=10)
        if not top_jobs:
            return jsonify({"error": "Không tìm thấy công việc trong DB."}), 500

        # Candidate vectors
        candidate_vectors = job_vectors[[j["job_idx"] for j in top_jobs]]
        # Because job_vectors and vector are normalized, similarity = dot product
        sims = np.dot(candidate_vectors, vector)
        sims = np.clip(sims, -1.0, 1.0)  # numeric safety
        # For matching we only consider non-negative similarity
        sims = np.clip(sims, 0.0, 1.0)

        logging.info(f"Similarity raw: {[float(round(s,4)) for s in sims]}")

        # SKILL MATCH (token-based, safer)

        raw_skills = ner.get("skills", []) or []
        # ensure list of strings
        if isinstance(raw_skills, str):
            raw_skills = [raw_skills]
        skills = [str(s).lower().strip() for s in raw_skills if str(s).strip()]

        final_res = []
        for job, sim in zip(top_jobs, sims):
            job_text = str(job.get("job_text", "")).lower()
            job_words = set(re.findall(r"\b\w+\b", job_text))

            matched_skills = []
            for skill in skills:
                skill_words = set(re.findall(r"\b\w+\b", skill))
                # If any token of skill appears in job_words -> count as matched
                if skill_words and (skill_words & job_words):
                    matched_skills.append(skill)

            # skill match percent
            if skills:
                skill_match = round(len(matched_skills) / len(skills) * 100, 2)
            else:
                skill_match = 0.0

            # Avoid false 100% when job text contains many common tokens
            if skill_match > 95 and len(matched_skills) < len(skills):
                skill_match = 90.0

            # final score (in [0,1])
            final_score = float(ALPHA * float(sim) + BETA * (skill_match / 100.0))
            final_score = max(0.0, min(final_score, 1.0))

            final_res.append(
                {
                    "job_idx": int(job["job_idx"]),
                    "job_file": job["job_file"],
                    "company": job["company"],
                    "similarity": float(round(float(sim), 4)),  # as fraction 0..1
                    "matched_skills": matched_skills or [],
                    "skill_match_percent": float(skill_match),
                    "final_score_percent": float(round(final_score * 100.0, 2)),
                }
            )

        # sort and take top 5
        final_res = sorted(final_res, key=lambda x: x["final_score_percent"], reverse=True)[:5]
        logging.info(f"Top matches for {filename}: {[j['job_file'] for j in final_res]}")

        # Return ner fields and matches
        return jsonify(
            {
                "ner": {
                    "name": ner.get("name", "Không rõ"),
                    "email": ner.get("email", "Không rõ"),
                    "phone": ner.get("phone", "Không rõ"),
                    "skills": skills,
                },
                "top_matches": final_res,
            }
        )

    except Exception as e:
        logging.exception("Upload error")
        return jsonify({"error": str(e)}), 500


@app.route("/job_detail/<int:job_idx>", methods=["GET"])
def job_detail(job_idx):
    if job_idx < 0 or job_idx >= len(job_meta):
        return jsonify({"error": "Job không tồn tại"}), 404
    meta = job_meta[job_idx]
    details = {
        "job_title": meta.get("Job Title") or meta.get("job_file") or f"Job {job_idx}",
        "company": meta.get("Company") or meta.get("Company Name") or "Không rõ",
        "salary": meta.get("Salary Range") or meta.get("Mức lương") or "Không rõ",
        "location": meta.get("location") or meta.get("Địa điểm") or "Không rõ",
        "experience": meta.get("Experience") or meta.get("Kinh nghiệm") or "Không rõ",
        "deadline": meta.get("Deadline") or meta.get("Hạn nộp hồ sơ") or "Không rõ",
        "description": meta.get(text_col, "Không có mô tả."),
    }
    return jsonify(details)

if __name__ == "__main__":
    print("✅ Open: http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000, use_reloader=False)
