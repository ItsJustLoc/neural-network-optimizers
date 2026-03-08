# Neural Network Optimizers From Scratch (NumPy)

This project implements several neural network optimization algorithms **from scratch using NumPy**, including mini-batch gradient descent, Momentum, and Adam.

The goal of this project is to understand how modern deep learning optimizers work internally by implementing them **without using machine learning frameworks such as PyTorch or TensorFlow**.

---

# Features

- Fully vectorized neural network implementation
- Mini-batch gradient descent training
- Momentum optimizer
- Adam optimizer
- Training cost tracking
- Modular ML project structure

---

# Optimizers Implemented

| Optimizer | Description |
|----------|-------------|
| Gradient Descent | Basic parameter updates using gradients |
| Mini-Batch SGD | Stochastic gradient descent using batches |
| Momentum | Accelerates training using velocity accumulation |
| Adam | Adaptive learning rate using first and second moment estimates |

---

# Tech Stack

- Python
- NumPy
- SciPy
- Matplotlib

---
## Results

### Decision Boundary

The trained neural network learns a nonlinear decision boundary separating the two classes in the dataset.

![Decision Boundary](outputs/decision_boundary.png)

---

### Training Cost

Training cost decreases steadily during optimization.

![Training Cost](outputs/training_cost.png)

---

### Learning Rate Schedule

When using learning rate decay, the learning rate gradually decreases to stabilize training.

![Learning Rate](outputs/learning_rate_schedule.png)

---

### Optimizer Comparison

Comparison of convergence behavior for different optimizers.

- Gradient Descent
- Momentum
- Adam

Adam converges significantly faster and more smoothly.

![Optimizer Comparison](outputs/optimizer_comparison.png)

# Installation

Clone the repository:

git clone https://github.com/ItsJustLoc/neural-network-optimizers.git
cd neural-network-optimizers

Install dependencies:

pip install -r requirements.txt

---

# Running Training

Run the training script:

python src/train.py

The script will:

1. Load the dataset
2. Initialize the neural network
3. Train using the selected optimizer
4. Print the training cost periodically

Example output:

Epoch 0 cost: 0.69
Epoch 1000 cost: 0.42
Epoch 2000 cost: 0.27

Adam typically converges faster than vanilla gradient descent.

---

# Learning Goals

This project focuses on understanding:

* how gradient descent updates neural network weights
* why momentum improves training speed
* how Adam adapts learning rates per parameter
* how mini-batch training improves convergence

---

# Future Improvements

Possible extensions for the project:

* Add optimizer comparison plots
* Implement RMSProp optimizer
* Add learning rate decay
* Visualize decision boundaries
* Extend to deeper neural networks

---

# Author

Loc Nguyen

