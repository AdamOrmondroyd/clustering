import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


class Convex:
    def __init__(self, logl, prior):
        self.logl = logl
        self.prior = prior

    def __call__(self, position_matrix):
        print("Convex clustering", flush=True)
        kmeans = KMeans(n_clusters=2, init='k-means++')
        labels = kmeans.fit_predict(position_matrix)
        if silhouette_score(position_matrix, labels) <= 0:
            print("silhouette failure", flush=True)
            return np.zeros_like(labels)
        # to be safe, put labels in ascending order
        if labels[0] == 1:
            labels = 1 - labels
        midpoint = (kmeans.cluster_centers_[0] + kmeans.cluster_centers_[1]) / 2
        logL_0 = self.logl(self.prior(kmeans.cluster_centers_[0]))
        logL_1 = self.logl(self.prior(kmeans.cluster_centers_[1]))
        logL_mid = self.logl(self.prior(midpoint))
        if logL_mid > logL_0 or logL_mid > logL_1:
            print("Single mode from midpoint comparison", flush=True)
            return np.zeros_like(labels, dtype=int)
        print("Two modes!", flush=True)
        return labels
