from src.controller.train_controller import TrainController
from src.data_loader import load_20_newsgroups, load_20_newsgroups_parquet


def main():
    print("Loading data...")
    df = load_20_newsgroups_parquet()

    controller = TrainController(n_iter=10)

    print("Training model...")
    model = controller.train(df["text"])

    print("Saving model...")
    controller.save()

    print("Training completed + model saved")


if __name__ == "__main__":
    main()
