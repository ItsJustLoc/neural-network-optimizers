from src.utils import (
    load_dataset,
    accuracy,
    plot_costs,
    plot_learning_rates,
    plot_decision_boundary,
)
from src.model import train_model


def main():
    train_X, train_Y, test_X, test_Y = load_dataset("data/data.mat")

    layers_dims = [train_X.shape[0], 5, 2, 1]

    parameters, costs, learning_rates = train_model(
        train_X,
        train_Y,
        layers_dims,
        optimizer="adam",
        learning_rate=0.0007,
        mini_batch_size=64,
        num_epochs=10000,
        print_cost=True,
        decay="scheduled",      # None, "continuous", "scheduled"
        decay_rate=0.3,
        time_interval=1000,
    )

    train_acc = accuracy(train_X, train_Y, parameters)
    print(f"Train accuracy: {train_acc:.4f}")

    if test_X is not None and test_Y is not None:
        test_acc = accuracy(test_X, test_Y, parameters)
        print(f"Test accuracy: {test_acc:.4f}")

    plot_costs(costs, save_path="outputs/training_cost.png")
    plot_learning_rates(
        learning_rates,
        save_path="outputs/learning_rate_schedule.png",
    )
    plot_decision_boundary(
        train_X,
        train_Y,
        parameters,
        save_path="outputs/decision_boundary.png",
    )


if __name__ == "__main__":
    main()
