
from data_prep import get_loan_data
from train_keras import train_keras_model
from rf_model import train_rf_model


def main():
    csv_path = r"C:\Users\hasit\OneDrive\Desktop\ds_internship_portfolio\loan_approval.csv"
    epochs = 200
    learning_rate = 0.01

    # Data Preparation
    x_train, x_test, y_train, y_test = get_loan_data(csv_path)

    #  Random Forest Training
    rf_accuracy = train_rf_model(x_train, x_test, y_train, y_test)

    #  Keras Training
    _, keras_accuracy = train_keras_model(
        x_train, x_test, y_train, y_test, epochs, learning_rate)
    # Accuracy
    print(f"random forest Model Accuracy: {rf_accuracy:.2f}%")
    print(f"Keras Model Accuracy   : {keras_accuracy:.2f}%")


if __name__ == "__main__":
    main()
