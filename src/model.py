import numpy as np

from src.utils import relu, sigmoid, initialize_parameters, compute_cost
from src.optimizers import (
    random_mini_batches,
    update_parameters_gd,
    initialize_velocity,
    update_parameters_momentum,
    initialize_adam,
    update_parameters_adam,
    update_lr,
    schedule_lr_decay,
)


def forward_propagation(X, parameters):
    """
    3-layer NN:
    LINEAR -> RELU -> LINEAR -> RELU -> LINEAR -> SIGMOID
    """
    W1, b1 = parameters["W1"], parameters["b1"]
    W2, b2 = parameters["W2"], parameters["b2"]
    W3, b3 = parameters["W3"], parameters["b3"]

    Z1 = np.dot(W1, X) + b1
    A1 = relu(Z1)

    Z2 = np.dot(W2, A1) + b2
    A2 = relu(Z2)

    Z3 = np.dot(W3, A2) + b3
    AL = sigmoid(Z3)

    cache = (Z1, A1, W1, Z2, A2, W2, Z3, AL, W3)
    return AL, cache


def backward_propagation(X, Y, cache):
    """
    Backpropagation for the 3-layer network.
    """
    m = X.shape[1]
    (Z1, A1, W1, Z2, A2, W2, Z3, AL, W3) = cache

    if Y.shape != AL.shape:
        raise ValueError(f"Y shape {Y.shape} must match AL shape {AL.shape}")

    dZ3 = AL - Y
    dW3 = (1 / m) * np.dot(dZ3, A2.T)
    db3 = (1 / m) * np.sum(dZ3, axis=1, keepdims=True)

    dA2 = np.dot(W3.T, dZ3)
    dZ2 = dA2 * (A2 > 0)
    dW2 = (1 / m) * np.dot(dZ2, A1.T)
    db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

    dA1 = np.dot(W2.T, dZ2)
    dZ1 = dA1 * (A1 > 0)
    dW1 = (1 / m) * np.dot(dZ1, X.T)
    db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

    grads = {
        "dW1": dW1,
        "db1": db1,
        "dW2": dW2,
        "db2": db2,
        "dW3": dW3,
        "db3": db3,
    }
    return grads


def train_model(
    X,
    Y,
    layers_dims,
    optimizer="adam",
    learning_rate=0.0007,
    mini_batch_size=64,
    beta=0.9,
    beta1=0.9,
    beta2=0.999,
    epsilon=1e-8,
    num_epochs=10000,
    print_cost=True,
    seed=10,
    decay=None,
    decay_rate=1.0,
    time_interval=1000,
):
    """
    Train 3-layer NN using gd, momentum, or adam.

    decay:
      None
      "continuous"
      "scheduled"
    """
    costs = []
    learning_rates = []
    t = 0
    initial_lr = learning_rate

    parameters = initialize_parameters(layers_dims, seed=3)

    if optimizer == "momentum":
        v = initialize_velocity(parameters)
    elif optimizer == "adam":
        v, s = initialize_adam(parameters)

    for epoch in range(num_epochs):
        seed += 1
        minibatches = random_mini_batches(X, Y, mini_batch_size, seed)
        epoch_cost = 0.0

        for minibatch_X, minibatch_Y in minibatches:
            AL, cache = forward_propagation(minibatch_X, parameters)
            minibatch_cost = compute_cost(AL, minibatch_Y)
            epoch_cost += minibatch_cost * minibatch_X.shape[1]

            grads = backward_propagation(minibatch_X, minibatch_Y, cache)

            if optimizer == "gd":
                parameters = update_parameters_gd(parameters, grads, learning_rate)

            elif optimizer == "momentum":
                parameters, v = update_parameters_momentum(
                    parameters, grads, v, beta, learning_rate
                )

            elif optimizer == "adam":
                t += 1
                parameters, v, s = update_parameters_adam(
                    parameters,
                    grads,
                    v,
                    s,
                    t,
                    learning_rate=learning_rate,
                    beta1=beta1,
                    beta2=beta2,
                    epsilon=epsilon,
                )
            else:
                raise ValueError("optimizer must be 'gd', 'momentum', or 'adam'")

        epoch_cost /= X.shape[1]

        if print_cost and epoch % 1000 == 0:
            print(f"Epoch {epoch}: cost = {epoch_cost:.6f}, lr = {learning_rate:.8f}")

        if epoch % 100 == 0:
            costs.append(epoch_cost)
            learning_rates.append(learning_rate)

        if decay == "continuous":
            learning_rate = update_lr(initial_lr, epoch + 1, decay_rate)
        elif decay == "scheduled":
            learning_rate = schedule_lr_decay(
                initial_lr,
                epoch + 1,
                decay_rate,
                time_interval=time_interval,
            )

    return parameters, costs, learning_rates
