import os

import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster import hierarchy
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sns.set(style="whitegrid", font_scale=1.1)


def ensure_folder(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_pca_scatter(X, labels, title: str, out_path: str = None):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    plt.figure(figsize=(10, 7))
    palette = sns.color_palette("tab10", n_colors=len(set(labels)))
    sns.scatterplot(
        x=coords[:, 0], y=coords[:, 1], hue=labels, palette=palette, legend="full", s=40
    )
    plt.title(title)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    if out_path:
        ensure_folder(os.path.dirname(out_path))
        plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()


def plot_tsne_scatter(X, labels, title: str, out_path: str = None):
    tsne = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto")
    coords = tsne.fit_transform(X)
    plt.figure(figsize=(10, 7))
    palette = sns.color_palette("tab10", n_colors=len(set(labels)))
    sns.scatterplot(
        x=coords[:, 0], y=coords[:, 1], hue=labels, palette=palette, legend="full", s=40
    )
    plt.title(title)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    if out_path:
        ensure_folder(os.path.dirname(out_path))
        plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()


def plot_dendrogram(
    X, title: str, out_path: str = None, truncate_mode: str = "lastp", p: int = 30
):
    plt.figure(figsize=(12, 8))
    linkage = hierarchy.linkage(X, method="ward")
    hierarchy.dendrogram(linkage, truncate_mode=truncate_mode, p=p)
    plt.title(title)
    plt.xlabel("Sample index or cluster size")
    plt.ylabel("Distance")
    if out_path:
        ensure_folder(os.path.dirname(out_path))
        plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
