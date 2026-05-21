import os

import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterSampler

from src.evaluation import compute_metrics, top_terms
from src.pipeline import build_pipeline


class TrainController:
    def __init__(self, n_iter=10):
        self.n_iter = n_iter
        self.best_score = -1
        self.best_model = None

    def param_space(self):
        return {
            "n_clusters": [5, 8, 10, 12, 15],
            "model_name": ["kmeans", "gmm", "hierarchical"],
            "feature_type": ["embedding", "tfidf"],
        }


def train(self, X_text):
    for params in ParameterSampler(self.param_space(), self.n_iter):
        pipeline = build_pipeline(
            model_name=params["model_name"],
            feature_type=params["feature_type"],
            n_clusters=params["n_clusters"],
        )

        pipeline.fit(X_text)

        X_clean = pipeline.named_steps["cleaning"].transform(X_text)

        X_features = pipeline.named_steps["features"].transform(X_clean)

        X_norm = pipeline.named_steps["normalize"].transform(X_features)

        X_final = pipeline.named_steps["pca"].transform(X_norm)

        model = pipeline.named_steps["model"]

        if hasattr(model, "labels_"):
            labels = model.labels_

        elif hasattr(model, "predict"):
            labels = model.predict(X_final)

        else:
            raise ValueError("Model does not support labels or predict")

        if params["feature_type"] == "tfidf":
            vectorizer = pipeline.named_steps["features"].vectorizer

            clusters_terms = top_terms(X_features, labels, vectorizer)

            print("\nTop Terms:")

            for cluster_id, terms in clusters_terms:
                print(f"\nCluster {cluster_id}")
                print(", ".join(terms))

        metrics = compute_metrics(X_final, labels)

        sil = metrics["silhouette"]
        db = metrics["davies_bouldin"]
        score = metrics["score"]

        print("\n==============================")
        print("Params:", params)
        print("Silhouette:", sil)
        print("Davies Bouldin:", db)
        print("Final Score:", score)

        # Save Best Model
        if score > self.best_score:
            self.best_score = score
            self.best_model = pipeline

    return self.best_model

    def save(self, path="models/best_model.pkl"):
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.best_model, path)
