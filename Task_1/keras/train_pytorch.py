
import torch


def train_pt_model(x_train, x_test, y_train, y_test, epochs=100, lr=0.01):

    # Convert into PyTorch tensors
    X_train_pt = torch.tensor(x_train, dtype=torch.float32)
    X_test_pt = torch.tensor(x_test,  dtype=torch.float32)
    y_train_pt = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    y_test_pt = torch.tensor(y_test,  dtype=torch.float32).unsqueeze(1)

    model = torch.nn.Sequential(
        torch.nn.Linear(3, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 4),
        torch.nn.ReLU(),
        torch.nn.Linear(4, 1),
        torch.nn.Sigmoid()
    )

    loss_fn = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    for _ in range(epochs):
        y_pred = model(X_train_pt)
        loss = loss_fn(y_pred, y_train_pt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    # Evaluation
    model.eval()
    with torch.no_grad():
        y_pred_test = model(X_test_pt)
        predicted = (y_pred_test >= 0.5).float()
        accuracy = (predicted == y_test_pt).float().mean().item() * 100

    # Save model weights
    torch.save(model.state_dict(), 'model2.pkl')

    return losses, accuracy
