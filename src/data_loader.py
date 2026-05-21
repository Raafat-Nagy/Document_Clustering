import pandas as pd
from sklearn.datasets import fetch_20newsgroups


def load_20_newsgroups(subset="train", categories=None):
    dataset = fetch_20newsgroups(
        subset=subset,
        categories=categories,
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )

    df = pd.DataFrame(
        {
            "text": dataset.data,
            "target": dataset.target,
            "target_name": [dataset.target_names[i] for i in dataset.target],
        }
    )

    return df, dataset


def load_20_newsgroups_parquet():
    return pd.read_parquet("src/data/df.parquet")
