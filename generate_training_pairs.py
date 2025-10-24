import os, pandas as pd, numpy as np, random
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
import docx
from PIL import Image
import pytesseract


#Cấu hình thư mục

CV_FOLDER = "./datasets/resume_dataset/"
JOB_CSV = "./vector_db/job_mapping.csv"
OUTPUT_CSV = "training_pairs.csv"

model = SentenceTransformer('all-MiniLM-L6-v2')

#Hàm đọc CV

def read_file(file_path):
    ext = file_path.lower()
    try:
        if ext.endswith(".txt"):
            return open(file_path, encoding="utf-8").read()
        elif ext.endswith(".pdf"):
            return "".join([p.extract_text() or "" for p in PdfReader(file_path).pages])
        elif ext.endswith(".docx"):
            return "\n".join([p.text for p in docx.Document(file_path).paragraphs])
        elif ext.endswith((".png",".jpg",".jpeg")):
            return pytesseract.image_to_string(Image.open(file_path))
    except:
        return ""
    return ""

#Load job dataset

job_df = pd.read_csv(JOB_CSV)
job_texts = job_df["job_text"].tolist() if "job_text" in job_df.columns else job_df["job_file"].tolist()


#Thu thập CV

cv_files = [os.path.join(dp, f) for dp, dn, fn in os.walk(CV_FOLDER)
             for f in fn if f.lower().endswith((".pdf",".docx",".txt",".png",".jpg"))]

if not cv_files:
    raise FileNotFoundError(f"Không tìm thấy CV trong {CV_FOLDER}")

print(f"Đã tìm thấy {len(cv_files)} CV và {len(job_texts)} job mô tả.")

#Sinh dữ liệu train

train_data = []

for cv_file in cv_files:
    text = read_file(cv_file)
    if not text.strip():
        continue
    # Chọn 1 job ngẫu nhiên làm match = 1
    job_pos = random.choice(job_texts)
    train_data.append({
        "cv_text": text[:3000],
        "job_text": job_pos[:3000],
        "label": 1
    })
    # Chọn 1 job ngẫu nhiên khác làm match = 0
    job_neg = random.choice(job_texts)
    train_data.append({
        "cv_text": text[:3000],
        "job_text": job_neg[:3000],
        "label": 0
    })


#Lưu ra CSV

df = pd.DataFrame(train_data)
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print(f" Đã tạo file {OUTPUT_CSV} với {len(df)} dòng dữ liệu (CV ↔ Job).")
print("Giờ bạn có thể chạy: python train_ranking.py")
