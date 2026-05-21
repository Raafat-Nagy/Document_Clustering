# Document Clustering Project

This project applies Unsupervised Learning techniques to cluster and analyze large-scale text datasets.  
It explores how documents can be grouped based on semantic similarity using different feature extraction and clustering methods.

---

# Project Overview

The system processes raw text data and performs:

- Data preprocessing
- Feature extraction (TF-IDF + Embeddings)
- Clustering using multiple algorithms
- Model evaluation and comparison
- Cluster interpretation and visualization
- Optional inference via Streamlit app

---

# Datasets Used

This project supports:

- 20 Newsgroups Dataset
- Wikipedia People Dataset (optional / extensible)

Each dataset contains unlabelled text documents used for unsupervised clustering.

---

# Techniques Used

## Feature Extraction

- TF-IDF Vectorization
- Sentence-BERT Embeddings (`all-MiniLM-L6-v2`)

## Clustering Algorithms

- K-Means
- Gaussian Mixture Models (GMM)
- Agglomerative Hierarchical Clustering

---

# Evaluation Metrics

To evaluate clustering quality:

- Silhouette Score
- Davies-Bouldin Index
- Custom combined scoring function

---

# Visualization

The project includes multiple visualization techniques:

- PCA 2D projection
- t-SNE visualization
- Dendrogram (Hierarchical Clustering)

---

# Project Structure

```

src/
│
├── clustering.py
├── data_loader.py
├── preprocessing.py
├── pipeline.py
├── train.py
├── predict.py
├── evaluation.py
├── utils.py
├── visualization.py
│
└── controller/
└── train_controller.py

models/
└── best_model.pkl

app.py

```

---

# Installation

```bash
pip install -r requirements.txt
```

---

# Training the Model

Run training pipeline:

```bash
python src/train.py
```

This will:

- Train multiple models
- Evaluate performance
- Save the best model to `models/best_model.pkl`

---

# Running Inference

```bash
python src/predict.py
```

---

# Streamlit App

Run interactive web app:

```bash
streamlit run app.py
```

Features:

- Input custom text
- Predict cluster label
- View results in table format

---

# Key Features

- Fully modular ML pipeline
- Multiple clustering algorithms
- TF-IDF + Deep embeddings support
- Automated model selection
- Cluster interpretation (top terms + examples)
- Interactive Streamlit interface

---
