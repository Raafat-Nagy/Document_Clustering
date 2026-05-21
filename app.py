import joblib
import pandas as pd
import streamlit as st
import torch

from src.pipeline import (
    EmbeddingTransformer,
    NormalizeTransformer,
    PCATransformer,
    TFIDFTransformer,
)
from src.preprocessing import CustomTransformer


@st.cache_resource
def load_model():
    return joblib.load("models/best_model.pkl", mmap_mode=None)


model = load_model()

st.title("📊 Document Clustering App")
st.write("Enter text(s) and get cluster prediction")

text_input = st.text_area("Enter your text here", height=200)

if st.button("Predict Cluster"):
    if not text_input.strip():
        st.warning("Please enter some text")
    else:
        # support multiple lines
        texts = [t.strip() for t in text_input.split("\n") if t.strip()]

        # predict
        preds = []

        for t in texts:
            pred = model.predict([t])[0]
            preds.append(pred)

        # show results
        results = pd.DataFrame({"Text": texts, "Cluster": preds})

        st.success("Prediction Done!")

        st.dataframe(results)
