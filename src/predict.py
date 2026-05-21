import joblib
import numpy as np

from src.pipeline import (
    EmbeddingTransformer,
    NormalizeTransformer,
    PCATransformer,
    TFIDFTransformer,
    build_pipeline,
)
from src.preprocessing import CustomTransformer


def load_model(path="models/best_model.pkl"):
    return joblib.load(path)


def predict_texts(model, texts):
    """
    Works with:
    - KMeans
    - GMM
    - Hierarchical

    and with:
    - Embeddings
    - TF-IDF
    """

    import pandas as pd

    X_clean = model.named_steps["cleaning"].transform(pd.Series(texts))

    X_features = model.named_steps["features"].transform(X_clean)

    X_norm = model.named_steps["normalize"].transform(X_features)

    X_final = model.named_steps["pca"].transform(X_norm)

    clustering_model = model.named_steps["model"]

    if hasattr(clustering_model, "predict"):
        preds = clustering_model.predict(X_final)

    elif hasattr(clustering_model, "fit_predict"):
        preds = clustering_model.fit_predict(X_final)

    else:
        raise ValueError("Model does not support prediction")

    return preds


def main():
    model = load_model()

    texts = [
        "NASA launched a satellite into orbit",
        "The football match was exciting",
        "The graphics card improves 3D rendering performance",
    ]

    preds = predict_texts(model, texts)

    print("\nPredictions:")
    for text, label in zip(texts, preds):
        print(f"Cluster {label}: {text}")


if __name__ == "__main__":
    main()
