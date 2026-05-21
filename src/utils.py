import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def check_df_balancing(df: pd.DataFrame, target: str) -> pd.DataFrame:
    summary = pd.concat(
        [
            df[target].value_counts(),
            df[target].value_counts(normalize=True) * 100,
        ],
        axis=1,
    )
    summary.columns = ["Count", "Percentage"]
    return summary


def plot_class_distribution(df: pd.DataFrame, target: str):
    plt.figure(figsize=(14, 6))
    sns.countplot(
        data=df,
        x=target,
        order=df[target].value_counts().index,
    )
    plt.title("Class Distribution")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()


def print_cluster_samples(
    df: pd.DataFrame, text_col: str = "clean_text", n_samples: int = 3
):
    for cluster_id in sorted(df["cluster"].unique()):
        print(f"\n{'=' * 20} Cluster {cluster_id} {'=' * 20}")

        samples = df[df["cluster"] == cluster_id][text_col].head(n_samples).tolist()

        for i, text in enumerate(samples, start=1):
            print(f"\nSample {i}:")
            print(text[:300])
