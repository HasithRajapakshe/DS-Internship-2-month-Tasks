"""learning rate finder"""
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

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


lr_shedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=start_lr,
    decay_steps=epochs,
    decay_rate=0.9
)

optimizer = tf.keras.optimizers.Adam(learning_rate=lr_shedule)

model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(16, activation='relu', input_shape=(3,)),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    x_train, y_train,
    epochs=epochs,
    batch_size=32,
    validation_data=(x_test, y_test),
    verbose=1
)

# Fixed: Extract the float value using .numpy() for matplotlib
lrs = [lr_shedule(step).numpy() for step in range(1, epochs + 1)]
losses = history.history['loss']

# Plot
plt.plot(lrs, losses)
plt.xscale('log')
plt.xlabel('Learning Rate')
plt.ylabel('Loss')
plt.title('Learning Rate vs Loss')
plt.show()
