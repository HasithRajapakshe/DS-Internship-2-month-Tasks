import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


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

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

# assign model with activation function
model = torch.nn.Sequential(
    torch.nn.Linear(3, 8),
    torch.nn.ReLU(),
    torch.nn.Linear(8, 4),
    torch.nn.ReLU(),
    torch.nn.Linear(4, 1),
    torch.nn.Sigmoid()
)

# model training
loss_fn = torch.nn.BCELoss()
# one by one epoch update
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 100
for epoch in range(epochs):
    y_pred = model(X_train)
    loss = loss_fn(y_pred, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

model.eval()
with torch.no_grad():
    y_pred_test = model(X_test)
    predicted = (y_pred_test >= 0.5).float()
    accuracy = (predicted == y_test).float().mean()
    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

# model save
torch.save(model.state_dict(), 'model2.pth')
