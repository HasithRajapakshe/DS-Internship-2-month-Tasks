
from data_prep import get_loan_data
from train_keras import train_keras_model
from dropout import train_with_dropout
from weightdecay import train_with_weight_decay
from batchnor import train_with_bn


def main():
    # Configuration
    csv_path = r"C:\Users\hasit\OneDrive\Desktop\ds_internship_portfolio\loan_approval.csv"
    epochs = 100
    learning_rate = 0.01

    # Data Preparation
    x_train, x_test, y_train, y_test = get_loan_data(csv_path)

    #  Keras Training
    _, baseline_accuracy = train_keras_model(
        x_train, x_test, y_train, y_test, epochs, learning_rate)

    _, dropout_accuracy = train_with_dropout(
        x_train, x_test, y_train, y_test, epochs, learning_rate)

    _, wd_accuracy = train_with_weight_decay(
        x_train, x_test, y_train, y_test, epochs, learning_rate)

    _, bn_accuracy = train_with_bn(
        x_train, x_test, y_train, y_test, epochs, learning_rate)

    # Accuracy
    print(f"{'Baseline':<20} {baseline_accuracy:>9.2f}%")
    print(f"{'Dropout':<20} {dropout_accuracy:>9.2f}%")
    print(f"{'Weight Decay':<20} {wd_accuracy:>9.2f}%")
    print(f"{'Batch Normalization':<20} {bn_accuracy:>9.2f}%")


if __name__ == "__main__":
    main()
