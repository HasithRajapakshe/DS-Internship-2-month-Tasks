

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


def main():
    # Load data
    csv_path = r"C:\Users\hasit\OneDrive\Desktop\ds_internship_portfolio\loan_approval.csv"
    df = pd.read_csv(csv_path)

    features = ['income', 'credit_score', 'loan_amount']
    x_data = df[features].values
    y_data = df['loan_approved'].astype(int).values

    # Split
    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=0.2, random_state=42
    )

    # Standardize
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    #  Compare 5 different activation functions
    # remove negatives/nlp/lstm/cnn
    activations = ['relu', 'gelu', 'tanh', 'silu']
    accuracies = {}

    for act in activations:
        # Build model using the current activation function
        model = Sequential([
            Dense(16, activation=act, input_shape=(x_train_scaled.shape[1],)),
            Dense(8, activation=act),
            Dense(1, activation='sigmoid')
        ])

        model.compile(optimizer='adam', loss='binary_crossentropy',
                      metrics=['accuracy'])

        # Train model
        model.fit(x_train_scaled, y_train, epochs=15, batch_size=32)

        # Evaluate performance
        _, acc = model.evaluate(x_test_scaled, y_test)
        accuracies[act] = acc
        print(f"Accuracy: '{act}' activation function: {acc * 100:.2f}%")

    # view Plot
    plt.bar(accuracies.keys(), [v * 100 for v in accuracies.values()],
            color='skyblue', edgecolor='black')
    plt.title('Comparison of 5 Activation Functions')
    plt.xlabel('Activation Function')
    plt.ylabel('Test Accuracy (%)')
    plt.ylim(0, 100)
    plt.show()


if __name__ == '__main__':
    main()
