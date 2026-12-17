from functools import partial
import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS
from clustering.relabel import relabel


def _sklearn_clustering(estimator, name, position_matrix):
    """
    Noise points are labelled -1. Noise makes no sense for nested sampling:
    every live point must belong to a cluster.

    Passed to PolyChordLite, any -1 label makes it discard this clustering for
    that step and fall back to its own kNN, silently. So a custom clustering
    run may partly be kNN.
    """
    print(f"{name} clustering", flush=True)
    labels = estimator.fit_predict(position_matrix)
    mask = -1 != labels
    if not np.all(mask):
        print("found noise", flush=True)
    labels[mask] = relabel(labels[mask])
    print(f"found {max(labels)+1} clusters", flush=True)
    print(labels, flush=True)
    return labels


dbscan = partial(_sklearn_clustering, DBSCAN(eps=0.3), "DBSCAN")
hdbscan = partial(_sklearn_clustering, HDBSCAN(), "HDBSCAN")
optics = partial(_sklearn_clustering, OPTICS(cluster_method="dbscan"), "OPTICS")
