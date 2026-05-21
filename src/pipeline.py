from sentence_transformers import SentenceTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize

from src.preprocessing import CustomTransformer


class EmbeddingTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        embeddings = self.model.encode(list(X), show_progress_bar=True)
        return embeddings


class TFIDFTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, max_features=5000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, stop_words="english"
        )

    def fit(self, X, y=None):
        self.vectorizer.fit(X)
        return self

    def transform(self, X):
        return self.vectorizer.transform(X).toarray()


class NormalizeTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return normalize(X)


class PCATransformer(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=50):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components, random_state=42)

    def fit(self, X, y=None):
        self.pca.fit(X)
        return self

    def transform(self, X):
        return self.pca.transform(X)


def build_pipeline(
    model_name="kmeans", feature_type="embedding", n_clusters=8, random_state=42
):
    if feature_type == "embedding":
        feature_extractor = EmbeddingTransformer()

    elif feature_type == "tfidf":
        feature_extractor = TFIDFTransformer()

    else:
        raise ValueError("feature_type must be 'embedding' or 'tfidf'")

    if model_name == "kmeans":
        model = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10,
            algorithm="lloyd",
        )

    elif model_name == "gmm":
        model = GaussianMixture(
            n_components=n_clusters, covariance_type="tied", random_state=random_state
        )

    elif model_name == "hierarchical":
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")

    else:
        raise ValueError("model_name must be 'kmeans', 'gmm', or 'hierarchical'")

    return Pipeline(
        [
            ("cleaning", CustomTransformer()),
            ("features", feature_extractor),
            ("normalize", NormalizeTransformer()),
            ("pca", PCATransformer(n_components=50)),
            ("model", model),
        ]
    )
