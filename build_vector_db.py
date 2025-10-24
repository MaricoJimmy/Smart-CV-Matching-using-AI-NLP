# build_vector_db_flask.py
import pandas as pd
import numpy as np
import faiss
import os
from sentence_transformers import SentenceTransformer

# PATHS 
resume_full_path = "datasets/resume_dataset/resume/resume.csv"
job_full_path = "datasets/job_dataset/job_descriptions.csv"

resume_small_path = "datasets/resume_dataset/resume_small.csv"
job_small_path = "datasets/job_dataset/job_small.csv"
os.makedirs("vector_db", exist_ok=True)

#LOAD & SAMPLE DATASET 
def create_small_dataset(full_path, small_path, n=100):
    if not os.path.exists(small_path):
        df = pd.read_csv(full_path)
        df_small = df.sample(n=min(n,len(df)), random_state=42)
        df_small.to_csv(small_path, index=False)
        print(f"✅ Tạo dataset nhỏ: {small_path}")
    else:
        print(f"ℹ️ Dataset nhỏ đã tồn tại: {small_path}")

create_small_dataset(resume_full_path, resume_small_path)
create_small_dataset(job_full_path, job_small_path)

resume_df = pd.read_csv(resume_small_path)
job_df = pd.read_csv(job_small_path)

#CHUẨN HÓA CỘT 
resume_df['resume_file'] = resume_df['Resume_str'].fillna('').astype(str)
job_df['job_file'] = job_df['Job Title'].fillna('').astype(str)

#TEXT TO EMBEDDING
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_resume_texts(df):
    return df['resume_file'].tolist()

def get_job_texts(df):
    return (df['Job Description'].fillna('') + ' ' + df['Job Title'].fillna('')).tolist()

resume_texts = get_resume_texts(resume_df)
job_texts = get_job_texts(job_df)

resume_embeddings = model.encode(resume_texts, show_progress_bar=True)
job_embeddings = model.encode(job_texts, show_progress_bar=True)

#TẠO FAISS INDEX 
dim = resume_embeddings.shape[1]

resume_index = faiss.IndexFlatL2(dim)
resume_index.add(np.array(resume_embeddings, dtype='float32'))

job_index = faiss.IndexFlatL2(dim)
job_index.add(np.array(job_embeddings, dtype='float32'))

#LƯU FAISS + CSV
faiss.write_index(resume_index, "vector_db/resume_index.faiss")
faiss.write_index(job_index, "vector_db/job_index.faiss")

resume_df['resume_vector'] = [v.tolist() for v in resume_embeddings]
job_df['job_vector'] = [v.tolist() for v in job_embeddings]

resume_df.to_csv("vector_db/resume_mapping.csv", index=False)
job_df.to_csv("vector_db/job_mapping.csv", index=False)

print("✅ Vector DB chuẩn hóa xong! Có thể match 5 CV ↔ 5 Job nhanh chóng.")
