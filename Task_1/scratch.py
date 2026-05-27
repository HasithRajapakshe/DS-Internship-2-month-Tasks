"""Loan approval neural network from scratch."""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


df = pd.read_csv(
    r"C:\Users\hasit\OneDrive\Desktop\ds_internship_portfolio\loan_approval.csv")

SELECTED_COLUMNS = ['income', 'credit_score', 'loan_amount', 'loan_approved']
df = df[SELECTED_COLUMNS]
print(df.head())

x = df[['income', 'credit_score', 'loan_amount']].values
y = df[['loan_approved']].values.astype(int)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)

# Weight & Bias Initialisation
# Weights — layers 3 → 8 → 4 → 1 /3 inputs ,8 neurons,4 neurons,1 output
# 3 = number of inputs/prevent vanishing
W1 = np.random.randn(3, 8) * np.sqrt(2/3)
b1 = np.zeros((1, 8))
W2 = np.random.randn(8, 4) * np.sqrt(2/8)  # 8 = number of inputs
b2 = np.zeros((1, 4))
W3 = np.random.randn(4, 1) * np.sqrt(2/4)
b3 = np.zeros((1, 1))

learning_rate = 0.01

# use in ouput layer bacuse get the binary dicission


def sigmoid(z):

    return (1 / (1 + np.exp(-z)))

# relu use for prevent the vanishing and without using nagative values


def relu(z):

    return np.maximum(0, z)


def relu_derivative(z):

    # using in backpropagation to check the function 0 or 1.if the it is 0 block that and if it is 1 flow backpass
    return np.where(z > 0, 1, 0)


def forward(x_input):

    z1 = x_input @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    a2 = relu(z2)
    z3 = a2 @ W3 + b3
    a3 = sigmoid(z3)
    cache = (x_input, z1, a1, z2, a2, z3, a3)  # to use the backpropagation
    return a3, cache


def compute_loss(a3, y_true):

    m = y_true.shape[0]
    eps = 1e-9
    # binary cross entropy use for loan approvel or not approvel
    loss = -1/m * np.sum(y_true * np.log(a3 + eps) + (1 - y_true)
                         * np.log(1 - a3 + eps))
    return loss


def backward(x_input, y_true, cache):

    global W1, b1, W2, b2, W3, b3
    m = x_input.shape[0]  # input training samples
    (a0, z1, a1, z2, a2, _, a3) = cache

    dz3 = a3 - y_true
    dw3 = a2.T @ dz3 / m  # checking the slop of the derivative
    db3 = np.sum(dz3, axis=0, keepdims=True) / m

    da2 = dz3 @ W3.T
    dz2 = da2 * relu_derivative(z2)
    dw2 = a1.T @ dz2 / m
    db2 = np.sum(dz2, axis=0, keepdims=True) / m

    da1 = dz2 @ W2.T
    dz1 = da1 * relu_derivative(z1)
    dw1 = a0.T @ dz1 / m
    db1 = np.sum(dz1, axis=0, keepdims=True) / m

    W1 -= learning_rate * dw1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dw2
    b2 -= learning_rate * db2
    W3 -= learning_rate * dw3
    b3 -= learning_rate * db3


def train(x_input, y_true, num_epochs):

    for epoch in range(num_epochs):
        a3, cache = forward(x_input)
        loss = compute_loss(a3, y_true)
        backward(x_input, y_true, cache)
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")


EPOCHS = 100

train(x_train, y_train, EPOCHS)

a3_test, _ = forward(x_test)
y_pred = (a3_test > 0.5).astype(int)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

joblib.dump((W1, b1, W2, b2, W3, b3), 'model.pkl')
