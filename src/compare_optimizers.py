from src.utils import load_dataset, plot_optimizer_comparison, accuracy
from src.model import train_model


def run_experiment(train_X, train_Y, optimizer_name, learning_rate, num_epochs=5000):
    layers_dims = [train_X.shape[0], 5, 2, 1]

    parameters, costs, _ = train_model(
        train_X,
        train_Y,
        layers_dims,
        optimizer=optimizer_name,
        learning_rate=learning_rate,
        mini_batch_size=64,
        num_epochs=num_epochs,
        print_cost=False,
        decay=None,
    )

    train_acc = accuracy(train_X, train_Y, parameters)
    print(f"{optimizer_name} train accuracy: {train_acc:.4f}")

    return costs


def main():
    train_X, train_Y, _, _ = load_dataset("data/data.mat")

    cost_histories = {
        "gd": run_experiment(train_X, train_Y, "gd", learning_rate=0.01, num_epochs=5000),
        "momentum": run_experiment(train_X, train_Y, "momentum", learning_rate=0.01, num_epochs=5000),
        "adam": run_experiment(train_X, train_Y, "adam", learning_rate=0.0007, num_epochs=5000),
    }

    plot_optimizer_comparison(
        cost_histories,
        save_path="outputs/optimizer_comparison.png",
    )


if __name__ == "__main__":
    main()
