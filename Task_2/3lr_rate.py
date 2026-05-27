"""learning rate finder"""
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np

df = pd.read_csv(
    r"C:\Users\hasit\OneDrive\Desktop\ds_internship_portfolio\loan_approval.csv")

features = ['income', 'credit_score', 'loan_amount']
X = df[features].values
y = df['loan_approved'].astype(float).values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

x_train, x_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

epochs = 100
start_lr = 1e-4

exp_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=start_lr,
    decay_steps=epochs,
    decay_rate=0.9
)

cosine_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=start_lr,
    decay_steps=epochs
)

step_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
    boundaries=[33, 66],
    values=[start_lr, start_lr / 5, start_lr / 25]
)

schedulers = {
    "Exponential": exp_schedule,
    "Cosine":      cosine_schedule,
    "Step":        step_schedule,
}


def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation='relu', input_shape=(3,)),
        tf.keras.layers.Dense(8,  activation='relu'),
        tf.keras.layers.Dense(1,  activation='sigmoid')
    ])
    return model


results = {}
for name, schedule in schedulers.items():
    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=schedule),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_data=(x_test, y_test),
        verbose=0
    )
    results[name] = history

    # plot
epoch_range = np.arange(epochs)

plt.figure(figsize=(10, 4))
for name, schedule in schedulers.items():
    lrs = [schedule(step).numpy() for step in epoch_range]
    plt.plot(epoch_range, lrs, label=name, linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.show()

# plot for final accuracy

plt.figure(figsize=(10, 4))
for name, history in results.items():
    plt.plot(epoch_range, history.history['accuracy'], label=name, linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
