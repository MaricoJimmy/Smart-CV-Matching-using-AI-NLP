import pandas as pd
import numpy as np
import faiss
import os

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec


# =============================
# PATHS 
# =============================
resume_full_path = "datasets/processed/clean_resumes.csv"
job_full_path    = "datasets/processed/clean_jobs.csv"

resume_small_path = "datasets/processed/resume_small.csv"
job_small_path    = "datasets/processed/job_small.csv"

os.makedirs("vector_db", exist_ok=True)


# =============================
# LOAD DATA
# =============================
def create_small_dataset(full_path, small_path, n=200):
    if not os.path.exists(small_path):
        df = pd.read_csv(full_path)
        df_small = df.sample(n=min(n, len(df)), random_state=42)
        df_small.to_csv(small_path, index=False)
        print(f"✅ Created dataset: {small_path}")
    else:
        print(f"ℹ️ Small dataset exists: {small_path}")


create_small_dataset(resume_full_path, resume_small_path)
create_small_dataset(job_full_path, job_small_path)

resume_df = pd.read_csv(resume_small_path)
job_df = pd.read_csv(job_small_path)


# =============================
# TEXT NORMALIZATION
# =============================
print("\n[INFO] Normalizing text columns...")

resume_df["resume_file"] = resume_df["resume_text"].fillna("").astype(str)
job_df["job_file"] = job_df["job_text"].fillna("").astype(str)

resume_texts = resume_df["resume_file"].tolist()
job_texts = job_df["job_file"].tolist()

documents = resume_texts + job_texts
print(f"Resumes: {len(resume_texts)}, Jobs: {len(job_texts)}")


# =============================
# 1️⃣ TF-IDF
# =============================
print("\n[INFO] Building TF-IDF vectors...")

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_matrix = tfidf.fit_transform(documents).toarray()

np.save("vector_db/tfidf_vectors.npy", tfidf_matrix)
print("✅ Saved: vector_db/tfidf_vectors.npy")


# =============================
# 2️⃣ WORD2VEC
# =============================
print("\n[INFO] Training Word2Vec...")

tokens = [doc.split() for doc in documents]

w2v_model = Word2Vec(
    sentences=tokens,
    vector_size=300,
    window=5,
    min_count=2,
    workers=4
)

def doc_vector(words):
    words = [w for w in words if w in w2v_model.wv]
    if not words:
        return np.zeros(300)
    return np.mean(w2v_model.wv[words], axis=0)

word2vec_vectors = np.array([doc_vector(doc) for doc in tokens])

np.save("vector_db/word2vec_vectors.npy", word2vec_vectors)
print("✅ Saved: vector_db/word2vec_vectors.npy")


# =============================
# 3️⃣ SENTENCE-BERT + FAISS
# =============================
print("\n[INFO] Generating SBERT embeddings & FAISS index...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

resume_embeddings = model.encode(resume_texts, show_progress_bar=True)
job_embeddings = model.encode(job_texts, show_progress_bar=True)

dim = resume_embeddings.shape[1]

resume_index = faiss.IndexFlatL2(dim)
resume_index.add(np.array(resume_embeddings, dtype="float32"))

job_index = faiss.IndexFlatL2(dim)
job_index.add(np.array(job_embeddings, dtype="float32"))

faiss.write_index(resume_index, "vector_db/resume_index.faiss")
faiss.write_index(job_index, "vector_db/job_index.faiss")

resume_df["resume_vector"] = [v.tolist() for v in resume_embeddings]
job_df["job_vector"] = [v.tolist() for v in job_embeddings]

resume_df.to_csv("vector_db/resume_mapping.csv", index=False)
job_df.to_csv("vector_db/job_mapping.csv", index=False)

np.save("vector_db/sbert_vectors.npy", np.vstack((resume_embeddings, job_embeddings)))

print("\n🎯 DONE!")
print("TF-IDF + Word2Vec + SBERT + FAISS generated successfully.")
