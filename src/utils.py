import numpy as np
import scipy.io
import matplotlib.pyplot as plt


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)


def load_dataset(path):
    """
    Loads the dataset from a .mat file.

    Expected:
      X:    (m, 2)
      y:    (m, 1)
      Xval: optional
      yval: optional

    Returns:
      train_X: (2, m)
      train_Y: (1, m)
      test_X:  (2, m_test) or None
      test_Y:  (1, m_test) or None
    """
    data = scipy.io.loadmat(path)

    train_X = data["X"].T
    train_Y = data["y"].T

    test_X = data["Xval"].T if "Xval" in data else None
    test_Y = data["yval"].T if "yval" in data else None

    return train_X, train_Y, test_X, test_Y


def initialize_parameters(layer_dims, seed=3):
    """
    He initialization.
    """
    np.random.seed(seed)
    parameters = {}
    L = len(layer_dims)

    for l in range(1, L):
        parameters[f"W{l}"] = (
            np.random.randn(layer_dims[l], layer_dims[l - 1])
            * np.sqrt(2 / layer_dims[l - 1])
        )
        parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))

    return parameters


def compute_cost(AL, Y):
    """
    Binary cross-entropy averaged over a mini-batch.
    """
    m = Y.shape[1]
    eps = 1e-12
    AL = np.clip(AL, eps, 1 - eps)

    cost = -np.sum(Y * np.log(AL) + (1 - Y) * np.log(1 - AL)) / m
    return float(cost)


def predict(X, parameters):
    from src.model import forward_propagation

    AL, _ = forward_propagation(X, parameters)
    preds = (AL > 0.5).astype(int)
    return preds, AL


def accuracy(X, Y, parameters):
    preds, _ = predict(X, parameters)
    return float(np.mean(preds == Y))


def plot_costs(costs, save_path=None, title="Training Cost"):
    plt.figure()
    plt.plot(costs)
    plt.ylabel("cost")
    plt.xlabel("epochs (per 100)")
    plt.title(title)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_learning_rates(learning_rates, save_path=None):
    plt.figure()
    plt.plot(learning_rates)
    plt.ylabel("learning rate")
    plt.xlabel("epochs (per 100)")
    plt.title("Learning Rate Schedule")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_decision_boundary(X, Y, parameters, save_path=None, h=0.01):
    """
    Plot decision boundary for 2D dataset.
    X shape: (2, m)
    Y shape: (1, m)
    """
    if X.shape[0] != 2:
        raise ValueError("Decision boundary plot requires X to have shape (2, m).")

    x_min, x_max = X[0, :].min() - 1, X[0, :].max() + 1
    y_min, y_max = X[1, :].min() - 1, X[1, :].max() + 1

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h),
    )

    grid = np.c_[xx.ravel(), yy.ravel()].T
    preds, _ = predict(grid, parameters)
    Z = preds.reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.6)
    plt.scatter(X[0, :], X[1, :], c=Y.ravel(), edgecolors="k")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Decision Boundary")

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()


def plot_optimizer_comparison(cost_histories, save_path=None):
    """
    cost_histories example:
    {
        "gd": [...],
        "momentum": [...],
        "adam": [...]
    }
    """
    plt.figure()

    for name, costs in cost_histories.items():
        plt.plot(costs, label=name)

    plt.ylabel("cost")
    plt.xlabel("epochs (per 100)")
    plt.title("Optimizer Comparison")
    plt.legend()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()
