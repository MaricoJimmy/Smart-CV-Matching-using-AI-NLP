import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

tfidf = np.load("vector_db/tfidf_vectors.npy")
word2vec = np.load("vector_db/word2vec_vectors.npy")
sbert = np.load("vector_db/sbert_vectors.npy")

def evaluate(name, vectors, n_resume=100, n_job=100):
    resumes = vectors[:n_resume]
    jobs = vectors[n_resume:n_resume+n_job]

    sim = cosine_similarity(resumes, jobs)

    avg_top1 = np.mean(np.max(sim, axis=1))
    avg_mean = np.mean(sim)

    print(f"----- {name} -----")
    print("Avg Best Match Similarity:", round(avg_top1, 4))
    print("Avg Overall Similarity:", round(avg_mean, 4))
    print()

evaluate("TF-IDF", tfidf)
evaluate("Word2Vec", word2vec)
evaluate("Sentence-BERT", sbert)
