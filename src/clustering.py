from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


def fit_kmeans(X, n_clusters=8, random_state=42):
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    model.fit(X)
    return model


def fit_gmm(X, n_components=8, random_state=42):
    model = GaussianMixture(n_components=n_components, random_state=random_state)
    model.fit(X)
    return model
