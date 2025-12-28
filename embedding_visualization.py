import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

sbert = np.load("vector_db/sbert_vectors.npy")

pca = PCA(n_components=2)
reduced = pca.fit_transform(sbert)

plt.figure(figsize=(7,5))
plt.scatter(reduced[:,0], reduced[:,1], alpha=0.6)
plt.title("SBERT Embedding Visualization (PCA)")
plt.savefig("vector_db/embedding_visualization.png")

print("Saved visualization -> vector_db/embedding_visualization.png")
