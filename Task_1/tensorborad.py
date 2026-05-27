import os
import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import TensorBoard, LearningRateScheduler

df = pd.read_csv(
    r"C:\Users\hasit\OneDrive\Desktop\ds_internship_portfolio\loan_approval.csv")

X = df[['income', 'credit_score', 'loan_amount', 'years_employed', 'points']]
y = df['loan_approved'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

#  Use absolute path with proper separator to ensure TensorBoard finds logs
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(
    BASE_DIR, "logs", "fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
# Ensure the directory exists before training
os.makedirs(log_dir, exist_ok=True)

print(f"TensorBoard log directory: {log_dir}")

# Add update_freq, disable profile_batch, enable write_graph
tensorboard_callback = TensorBoard(
    log_dir=log_dir,
    histogram_freq=1,
    write_graph=True,
    write_images=True,

    update_freq='epoch',
    profile_batch=0
)

#  Add a file writer to manually flush summary data
file_writer = tf.summary.create_file_writer(log_dir)
file_writer.set_as_default()

print("Training model...")
history = model.fit(
    X_train_scaled,
    y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test_scaled, y_test),
    callbacks=[tensorboard_callback],
    verbose=1
)

#  Explicitly flush the writer after training
file_writer.flush()

loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=1)
print(f"\nFinal Test Accuracy: {accuracy * 100:.2f}%")

# Print the exact command to launch TensorBoard correctly
print(
    f"\nRun TensorBoard with:\ntensorboard --logdir={os.path.join(BASE_DIR, 'logs', 'fit')}")
