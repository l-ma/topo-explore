import spacy
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import re
import os

with open('/mnt/upschrimpf2/scratch/lmarinov/topo-explore/lpp_sections/unique_sentences_full_story.txt', 'r') as f:
    content = f.read()
    content_no_source = re.sub(r'\\', '', content)
    sentences = [s.strip() for s in content_no_source.strip().split('\n') if s.strip()]

print("Loading spaCy model")
try:
    nlp = spacy.load('en_core_web_md')
except OSError:
    spacy.cli.download('en_core_web_md')
    nlp = spacy.load('en_core_web_md')
print("Model loaded")

# Generate sentence embeddings (mean token representation)
sentence_vectors = [nlp(sentence).vector for sentence in sentences]
X = np.array(sentence_vectors)

n_clusters = 12
agg_clustering = AgglomerativeClustering(n_clusters=n_clusters)
labels = agg_clustering.fit_predict(X)

df = pd.DataFrame({
    'label': labels,
    'sentence': sentences
})

# PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
df['x'] = X_pca[:, 0]
df['y'] = X_pca[:, 1]

# Create main output directory
main_output_dir = f'{n_clusters}_agglomerative_clustering'
os.makedirs(main_output_dir, exist_ok=True)

plt.figure(figsize=(12, 8))
scatter = plt.scatter(df['x'], df['y'], c=df['label'], cmap='viridis', alpha=0.7)
plt.title('Agglomerative Clustering of Unique Sentences', fontsize=16)
plt.xlabel('PC1', fontsize=12)
plt.ylabel('PC2', fontsize=12)
plt.legend(handles=scatter.legend_elements()[0], labels=[f'Cluster {i}' for i in range(n_clusters)], title="Clusters")
plt.grid(True)
plt.savefig(os.path.join(main_output_dir, f'agglomerative_clustering_unique_sentences_{n_clusters}.png'))

print(f"\nClustering complete. The results are saved in '{main_output_dir}/agglomerative_clustering_unique_sentences_{n_clusters}.png'.")
print(f"Displaying the sentences for each of the {n_clusters} clusters below:")

# Print cluster assignments
for i in range(n_clusters):
    print(f"\n--- Cluster {i} ---")
    cluster_sentences = df[df['label'] == i]['sentence'].tolist()
    for sentence in cluster_sentences:
        print(f"- {sentence}")

# Save sentence vectors in the main directory
np.save(os.path.join(main_output_dir, f'sentence_vectors_{n_clusters}.npy'), X)

# Create subdirectory for individual cluster text files
cluster_output_dir = os.path.join(main_output_dir, 'full_story_unique_sentences_clusters')
os.makedirs(cluster_output_dir, exist_ok=True)

for i in range(n_clusters):
    filename = os.path.join(cluster_output_dir, f"cluster_{i}.txt")
    cluster_sentences = df[df['label'] == i]['sentence'].tolist()
    with open(filename, 'w', encoding='utf-8') as f:
        f.write('\n'.join(cluster_sentences))
        
    print(f"Cluster {i} ({len(cluster_sentences)} sentences) saved to {filename}")

print(f"\nAll outputs saved under directory: {main_output_dir}/")

