
import matplotlib.pyplot as plt
from data_prep import get_loan_data
from train_pytorch import train_pt_model
from train_keras import train_keras_model


def main():
    # Configuration
    csv_path = r"C:\Users\hasit\OneDrive\Desktop\ds_internship_portfolio\loan_approval.csv"
    epochs = 100
    learning_rate = 0.01

    # Data Preparation
    x_train, x_test, y_train, y_test = get_loan_data(csv_path)

    #  PyTorch Training
    pt_losses, pt_accuracy = train_pt_model(
        x_train, x_test, y_train, y_test, epochs, learning_rate)

    #  Keras Training
    keras_losses, keras_accuracy = train_keras_model(
        x_train, x_test, y_train, y_test, epochs, learning_rate)

    # Accuracy
    print(f"PyTorch Model Accuracy : {pt_accuracy:.2f}%")
    print(f"Keras Model Accuracy   : {keras_accuracy:.2f}%")

    # Graph Comparison
    plt.figure(figsize=(10, 6))
    plt.plot(pt_losses, label='PyTorch Loss', color='royalblue', linewidth=2)
    plt.plot(keras_losses, label='Keras Loss',
             color='darkorange', linestyle='--', linewidth=2)

    plt.title('Training Loss Curve Comparison',
              fontsize=13, fontweight='bold')
    plt.xlabel('Epochs', fontsize=11)
    plt.ylabel('Loss Value', fontsize=11)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.show()


if __name__ == "__main__":
    main()
