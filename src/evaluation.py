import numpy as np
from sklearn.metrics import davies_bouldin_score, silhouette_score


def compute_silhouette(X, labels):
    if len(set(labels)) < 2:
        return float("nan")
    return silhouette_score(X, labels)


def top_terms(X, labels, vectorizer, n=10):
    terms = vectorizer.get_feature_names_out()

    results = []

    for cluster_id in sorted(set(labels)):
        # Get rows of current cluster
        cluster_docs = X[labels == cluster_id]

        # Mean TF-IDF score
        mean_scores = cluster_docs.mean(axis=0)

        # Convert matrix to array
        mean_scores = np.asarray(mean_scores).flatten()

        # Top indices
        top_idx = mean_scores.argsort()[::-1][:n]

        # Top words
        top_words = [terms[i] for i in top_idx]

        results.append((cluster_id, top_words))

    return results


def compute_metrics(X, labels):
    """
    Returns clustering evaluation metrics
    """

    if len(set(labels)) < 2:
        return {
            "silhouette": float("nan"),
            "davies_bouldin": float("nan"),
            "score": float("nan"),
        }

    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)

    score = sil - (db * 0.1)

    return {
        "silhouette": sil,
        "davies_bouldin": db,
        "score": score,
    }
