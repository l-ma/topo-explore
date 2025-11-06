import spacy
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE

def calculate_intra_cluster_similarity(sentences):
    # Calculates average similarity of each sentence to the cluster's centroid using cosine similarity
    if len(sentences) < 2:
        return 1.0
    
    centroid = np.mean(sentences, axis=0).reshape(1, -1)
    similarities = cosine_similarity(sentences, centroid)
    return np.mean(similarities)

model = spacy.load('en_core_web_md')
print("Model loaded")

cluster_dir = 'full_story_unique_sentences_clusters'
cluster_files = sorted([f for f in os.listdir(cluster_dir) if f.endswith('.txt')])

cluster_data = {}
cluster_vectors = {}

print("Reading cluster files and generating embeddings")
for file in cluster_files:
    cluster_id = int(file.split('_')[1].split('.')[0])
    filepath = os.path.join(cluster_dir, file)
    with open(filepath, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
        cluster_data[cluster_id] = sentences
        # Generate vectors for the sentences in this cluster
        cluster_vectors[cluster_id] = np.array([model(s).vector for s in sentences])

print("Similarity metrics")
# Intra-cluster similarity
intra_similarity_scores = {}
for cid, vectors in cluster_vectors.items():
    score = calculate_intra_cluster_similarity(vectors)
    intra_similarity_scores[cid] = score

# Inter-cluster similarity
centroids = {cid: np.mean(vectors, axis=0) for cid, vectors in cluster_vectors.items()}
centroid_matrix = np.array([centroids[cid] for cid in sorted(centroids.keys())])
inter_similarity_matrix = cosine_similarity(centroid_matrix)

print("\n--- RESULTS ---")
print("\nIntra-Cluster Coherence (higher = better):")
for cid, score in intra_similarity_scores.items():
    print(f"  Cluster {cid}: {score:.4f}")

print("\nInter-Cluster Similarity Matrix (Lower off-diagonal is better):")
print(inter_similarity_matrix)

# Bar Chart for Intra-Cluster Similarity
plt.figure(figsize=(8, 6))
plt.bar(intra_similarity_scores.keys(), intra_similarity_scores.values(), color='skyblue')
plt.title('Intra-Cluster Coherence', fontsize=16)
plt.xlabel('Cluster ID', fontsize=12)
plt.ylabel('Average Cosine Similarity to Centroid', fontsize=12)
plt.xticks(list(intra_similarity_scores.keys()))
plt.ylim(0, 1)
plt.savefig('intra_cluster_coherence.png')
print("Saved intra-cluster coherence bar chart to 'intra_cluster_coherence.png'")

# Heatmap for Inter-Cluster Similarity
plt.figure(figsize=(8, 6))
sns.heatmap(inter_similarity_matrix, annot=True, cmap='coolwarm', fmt=".2f",
            xticklabels=sorted(centroids.keys()), yticklabels=sorted(centroids.keys()))
plt.title('Inter-Cluster Similarity (Centroids)', fontsize=16)
plt.xlabel('Cluster ID', fontsize=12)
plt.ylabel('Cluster ID', fontsize=12)
plt.savefig('inter_cluster_similarity_heatmap.png')
print("Saved inter-cluster similarity heatmap to 'inter_cluster_similarity_heatmap.png'")

# t-SNE Plot for Sentence Visualization
all_vectors = np.vstack([vecs for vecs in cluster_vectors.values()])
all_labels = np.hstack([[cid] * len(sents) for cid, sents in cluster_data.items()])

tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
tsne_results = tsne.fit_transform(all_vectors)

plt.figure(figsize=(12, 8))
scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=all_labels, cmap='viridis', alpha=0.7)
plt.title('t-SNE Visualization of Sentence Clusters', fontsize=16)
plt.xlabel('t-SNE Dimension 1', fontsize=12)
plt.ylabel('t-SNE Dimension 2', fontsize=12)
plt.legend(handles=scatter.legend_elements()[0], labels=[f'Cluster {i}' for i in sorted(cluster_data.keys())])
plt.grid(True)
plt.savefig('tsne_cluster_visualization.png')
print("Saved t-SNE visualization to 'tsne_cluster_visualization.png'")