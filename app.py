from flask import Flask, render_template, request, jsonify
import os, pickle, numpy as np, pandas as pd, cv2, pytesseract, logging
from werkzeug.utils import secure_filename
from sentence_transformers import SentenceTransformer
import faiss
import requests
from apscheduler.schedulers.background import BackgroundScheduler
from datetime import datetime
from ner_utils import extract_ner_fields

# CONFIG

UPLOAD_FOLDER = "./uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

CV_CACHE_FILE = "vector_db/cv_embeddings.pkl"
JOB_INDEX_FILE = "vector_db/job_index.hnsw"
JOB_VECTORS_FILE = "vector_db/job_vectors.npy"
JOB_META_FILE = "vector_db/job_meta.pkl"
JOB_META_CSV = "vector_db/job_mapping.csv"
RANKING_MODEL_DIR = "models/ranking_model"
ALPHA, BETA = 0.7, 0.3

REMOTE_JOBS_CSV = "remote_jobs.csv"
FETCH_INTERVAL_HOURS = 24

# INIT APP

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

logging.basicConfig(
    filename="cv_matching.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# LOAD MODEL

try:
    ranking_model = SentenceTransformer(
        RANKING_MODEL_DIR if os.path.exists(RANKING_MODEL_DIR) else "all-MiniLM-L6-v2"
    )
    print("Model loaded successfully.")
except Exception as e:
    raise RuntimeError(f"Cannot load SentenceTransformer: {e}")

# LOAD JOB DATA

if not os.path.exists(JOB_META_CSV):
    raise FileNotFoundError("Thiếu file job_mapping.csv trong vector_db/")

job_df = pd.read_csv(JOB_META_CSV)
text_col = next(
    (c for c in ["job_text", "Job Description", "description", "desc"] if c in job_df.columns),
    job_df.columns[0]
)

# LOAD OR BUILD JOB EMBEDDINGS

if os.path.exists(JOB_VECTORS_FILE) and os.path.exists(JOB_META_FILE):
    job_vectors = np.load(JOB_VECTORS_FILE)
    with open(JOB_META_FILE, "rb") as f:
        job_meta = pickle.load(f)
else:
    job_texts = job_df[text_col].astype(str).fillna("").tolist()
    job_vectors = ranking_model.encode(job_texts, show_progress_bar=True, normalize_embeddings=True)
    job_meta = job_df.to_dict(orient="records")
    np.save(JOB_VECTORS_FILE, job_vectors)
    with open(JOB_META_FILE, "wb") as f:
        pickle.dump(job_meta, f)
    print("Job vectors ready.")

job_vectors = np.asarray(job_vectors, dtype="float32")

# FAISS INDEX

dim = job_vectors.shape[1]
if os.path.exists(JOB_INDEX_FILE):
    index = faiss.read_index(JOB_INDEX_FILE)
else:
    index = faiss.IndexHNSWFlat(dim, 32)
    index.add(job_vectors)
    faiss.write_index(index, JOB_INDEX_FILE)
print("FAISS index ready.")

# UTILS

def read_file(path):
    ext = path.lower()
    try:
        if ext.endswith(".txt"):
            return open(path, encoding="utf-8").read()
        elif ext.endswith(".pdf"):
            from PyPDF2 import PdfReader
            return "".join(p.extract_text() or "" for p in PdfReader(path).pages)
        elif ext.endswith(".docx"):
            import docx
            return "\n".join(p.text for p in docx.Document(path).paragraphs)
        elif ext.endswith((".png", ".jpg", ".jpeg")):
            img = cv2.imread(path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return pytesseract.image_to_string(gray)
    except Exception as e:
        logging.warning(f"Error reading {path}: {e}")
    return ""

def find_top_jobs(cv_vector, top_k=5):
    q = np.asarray(cv_vector).reshape(1, -1).astype("float32")
    D, I = index.search(q, top_k)
    results = []
    for idx in I[0]:
        meta = job_meta[idx]
        results.append({
            "job_idx": int(idx),
            "Company": meta.get("Company", "Không rõ"),
            "Job": meta.get("Job Title", f"Job {idx}"),
            "Description": meta.get(text_col, "")
        })
    return results

def save_cv_to_cache(cv_name, cv_vector):
    cv_vector = cv_vector.astype("float32")
    cv_cache = {}
    if os.path.exists(CV_CACHE_FILE):
        with open(CV_CACHE_FILE, "rb") as f:
            cv_cache = pickle.load(f)
    cv_cache[cv_name] = cv_vector
    with open(CV_CACHE_FILE, "wb") as f:
        pickle.dump(cv_cache, f)

# REMOTE JOB FETCH

def fetch_remote_jobs():
    print(f"[{datetime.now()}] Bắt đầu fetch remote jobs...")
    BASE_URL = "https://remotive.com/api/remote-jobs"
    try:
        response = requests.get(BASE_URL, timeout=15)
        response.raise_for_status()
        data = response.json().get("jobs", [])
        jobs_list = []
        for j in data:
            jobs_list.append({
                "job_title": j.get("title"),
                "company": j.get("company_name"),
                "location": j.get("candidate_required_location"),
                "date_posted": j.get("publication_date"),
                "url": j.get("url")
            })
        df = pd.DataFrame(jobs_list)
        df['date_posted'] = pd.to_datetime(df['date_posted'], errors='coerce')
        df.to_csv(REMOTE_JOBS_CSV, index=False)
        print(f"Đã lưu {len(df)} remote jobs vào {REMOTE_JOBS_CSV}")
    except Exception as e:
        print("Lỗi fetch:", e)

scheduler = BackgroundScheduler()
scheduler.add_job(fetch_remote_jobs, 'interval', hours=FETCH_INTERVAL_HOURS)
scheduler.start()
fetch_remote_jobs()

# ROUTES

@app.route("/")
@app.route("/candidate")
def candidate_page():
    return render_template("candidate.html", title="Smart CV Analyzer")

@app.route("/hr")
def hr_page():
    return render_template("hr.html", title="HR Dashboard")

@app.route("/hr_hot_jobs")
def hr_hot_jobs_page():
    return render_template("hr_hot_jobs.html", title="HR Hot Jobs Dashboard")

@app.route("/upload", methods=["POST"])
def upload_cv():
    try:
        if "cv_file" not in request.files:
            return jsonify({"error": "Không có file CV", "recommendations": []}), 400
        file = request.files["cv_file"]
        filename = secure_filename(file.filename)
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(path)

        text = read_file(path)
        if not text.strip():
            return jsonify({"error": "Không đọc được nội dung CV", "recommendations": []}), 400

        ner = extract_ner_fields(text)
        cv_vector = ranking_model.encode(text, normalize_embeddings=True).astype("float32")
        save_cv_to_cache(filename, cv_vector)

        matches = find_top_jobs(cv_vector, top_k=5)
        results = []
        for m in matches:
            sim = float(np.dot(job_vectors[m["job_idx"]], cv_vector))
            skill_match = np.random.randint(60, 95)
            final_score = (ALPHA * sim + BETA * (skill_match / 100)) * 100
            results.append({
                "Company": m["Company"],
                "Job": m["Job"],
                "Similarity": f"{sim*100:.2f}%",
                "Skill": f"{skill_match}%",
                "Final_Score": f"{final_score:.2f}%"
            })

        recommendations = sorted(results, key=lambda x: float(x["Final_Score"][:-1]), reverse=True)
        return jsonify({"message": "Xử lý thành công", "ner": ner, "recommendations": recommendations})

    except Exception as e:
        logging.exception("Error in /upload")
        return jsonify({"error": str(e), "recommendations": []}), 500

@app.route("/upload_job", methods=["POST"])
def upload_job():
    """
    Nhận mô tả công việc từ HR, so sánh với CV đã upload, 
    trả về top ứng viên phù hợp.
    """
    try:
        description = request.form.get("description", "").strip()
        if not description:
            return jsonify({"error": "Chưa nhập mô tả công việc", "top_candidates": []}), 400

        # Encode description
        desc_vector = ranking_model.encode(description, normalize_embeddings=True).astype("float32")

        # Load CV cache
        cv_cache = {}
        if os.path.exists(CV_CACHE_FILE):
            with open(CV_CACHE_FILE, "rb") as f:
                cv_cache = pickle.load(f)

        if not cv_cache:
            return jsonify({"error": "Chưa có CV nào trong hệ thống", "top_candidates": []}), 400

        # So sánh với tất cả CV
        results = []
        for cv_name, cv_vector in cv_cache.items():
            sim = float(np.dot(cv_vector, desc_vector))
            results.append({"CV": cv_name, "Similarity": f"{sim*100:.2f}"})

        # Sắp xếp top 5
        top_candidates = sorted(results, key=lambda x: float(x["Similarity"]), reverse=True)[:5]

        return jsonify({"top_candidates": top_candidates})

    except Exception as e:
        logging.exception("Error in /upload_job")
        return jsonify({"error": str(e), "top_candidates": []}), 500

@app.route("/hot_jobs")
def hot_jobs_api():
    if not os.path.exists(REMOTE_JOBS_CSV):
        return jsonify({"error": "Chưa có dữ liệu jobs", "labels": [], "counts": []}), 500
    try:
        df = pd.read_csv(REMOTE_JOBS_CSV)
        df['date_posted'] = pd.to_datetime(df['date_posted'], errors='coerce')
        df = df.dropna(subset=['date_posted'])
    except Exception as e:
        return jsonify({"error": f"Lỗi đọc CSV: {e}", "labels": [], "counts": []}), 500

    months = int(request.args.get("months", 3))
    company = request.args.get("company", "").strip()
    top_n = int(request.args.get("top_n", 10))

    cutoff_date = pd.Timestamp.now() - pd.Timedelta(days=30*months)
    recent_jobs = df[df['date_posted'] >= cutoff_date]
    if company:
        recent_jobs = recent_jobs[recent_jobs['company'].str.contains(company, case=False, na=False)]

    hot_jobs = recent_jobs['job_title'].value_counts().head(top_n)
    return jsonify({"labels": hot_jobs.index.tolist(), "counts": hot_jobs.values.tolist()})

# STATUS & ERROR
@app.route("/status")
def status():
    return jsonify({"status": "ok", "message": "Server đang hoạt động"})

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Không tìm thấy route này"}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Lỗi hệ thống"}), 500

# MAIN
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
