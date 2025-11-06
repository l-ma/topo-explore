import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

# Using 'ward' method from https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
# The 'ward' method minimizes the variance of the clusters being merged
# Since 'ward' is used, the distance metric is euclidean
X = np.load('sentence_vectors.npy')
linked = linkage(X, method='ward')

plt.figure(figsize=(15, 8))
dendrogram(linked,
           orientation='top',
           distance_sort='descending',
           show_leaf_counts=True,
           truncate_mode='lastp', # Show only the last 'p' merged clusters
           p=12,
           )

plt.title('Hierarchical Clustering Dendrogram for Unique Sentences', fontsize=16)
plt.xlabel('Cluster Size (Number of Sentences)', fontsize=12)
plt.ylabel('Distance (Dissimilarity)', fontsize=12)
plt.savefig('dendrogram_unique_sentences.png')
plt.show()

print("Dendrogram saved as 'dendrogram_unique_sentences.png'")