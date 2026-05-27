import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

df = pd.read_csv(
    r"C:\Users\hasit\OneDrive\Desktop\ds_internship_portfolio\loan_approval.csv")

SELECTED_COLUMNS = ['income', 'credit_score', 'loan_amount', 'loan_approved']
df = df[SELECTED_COLUMNS]
print(df.head())

x = df[['income', 'credit_score', 'loan_amount']].values
y = df['loan_approved'].values.astype(int)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Convert into PyTorch tensors
X_train = torch.tensor(x_train, dtype=torch.float32)
X_test = torch.tensor(x_test,  dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(y_test,  dtype=torch.float32).unsqueeze(1)

print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

#  Manual weight & bias tensors
torch.manual_seed(42)

W1 = torch.randn(3, 32,  requires_grad=True)
b1 = torch.zeros(1, 32,  requires_grad=True)
W2 = torch.randn(32, 16,  requires_grad=True)
b2 = torch.zeros(1, 16,  requires_grad=True)
W3 = torch.randn(16, 1,  requires_grad=True)
b3 = torch.zeros(1, 1,  requires_grad=True)

params = [W1, b1, W2, b2, W3, b3]

# manual forward pass


def forward(X):
    h1 = torch.relu(X  @ W1 + b1)   # tensor operation
    h2 = torch.relu(h1 @ W2 + b2)   # tensor operation
    out = torch.sigmoid(h2 @ W3 + b3)
    return out

#  BCE loss (manual formula)


def bce_loss(y_pred, y_true):
    eps = 1e-8
    return -torch.mean(
        y_true * torch.log(y_pred + eps) +
        (1 - y_true) * torch.log(1 - y_pred + eps)
    )


#  training loop with manual gradient
lr = 0.01
epochs = 100

for epoch in range(epochs):
    #  Forward propagatiion
    y_pred = forward(X_train)

    # get loss
    loss = bce_loss(y_pred, y_train)

    #  Backward propagation
    loss.backward()

    # manual gradient descent update in backpropagation
    with torch.no_grad():
        for p in params:
            p -= lr * p.grad
            p.grad.zero_()

    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d}, Loss: {loss.item():.4f}")


with torch.no_grad():
    y_pred_test = forward(X_test)
    predicted = (y_pred_test >= 0.5).float()
    accuracy = (predicted == y_test).float().mean()
    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")


joblib.dump(params, 'model1.pkl')
