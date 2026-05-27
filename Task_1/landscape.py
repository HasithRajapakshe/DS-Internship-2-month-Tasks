from sklearn.decomposition import PCA
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential


df = pd.read_csv(
    r"C:\Users\hasit\OneDrive\Desktop\ds_internship_portfolio\loan_approval.csv")

features = ['income', 'credit_score', 'loan_amount']
X = df[features].values
y = df['loan_approved'].astype(float).values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

lr = 0.01
epochs = 50

model = Sequential([
    Input(shape=(3,)),
    Dense(8, activation='relu', name='dense_1'),
    Dense(4, activation='relu', name='dense_2'),
    Dense(1, activation='sigmoid', name='output')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=lr),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Create a train/test split for validation tracking
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

# Convert arrays to TensorFlow tensors
X_train_tf = tf.convert_to_tensor(X_train, dtype=tf.float32)
y_train_tf = tf.convert_to_tensor(y_train, dtype=tf.float32)

# get the weight from the model


def get_flat_weights(keras_model):
    weight_list = [w.numpy().flatten() for w in keras_model.trainable_weights]
    return np.concatenate(weight_list)


def set_flat_weights(keras_model, flat_array):
    idx = 0
    for w in keras_model.trainable_weights:
        shape = w.shape
        size = np.prod(shape)
        new_w = flat_array[idx: idx + size].reshape(shape)
        w.assign(new_w)
        idx += size

# Custom Keras Callback to track weights and gradient for epoch


class LandscapeAndGradientTracker(keras.callbacks.Callback):
    def __init__(self, x_data, y_data):
        super().__init__()
        self.x_data = x_data
        self.y_data = y_data
        self.weight_history = []
        # Target your explicit layer names
        self.grad_history = {'dense_1': [], 'dense_2': [], 'output': []}

    def on_train_begin(self, logs=None):
        # Save initial random weights
        self.weight_history.append(get_flat_weights(self.model))

    def on_epoch_end(self, epoch, logs=None):
        # Track current weights
        self.weight_history.append(get_flat_weights(self.model))

        #  Track gradients using GradientTape
        with tf.GradientTape() as tape:
            predictions = self.model(self.x_data, training=True)
            # Replicate binary crossentropy loss evaluation
            loss_value = tf.keras.losses.binary_crossentropy(
                self.y_data, tf.squeeze(predictions))
            loss_value = tf.reduce_mean(loss_value)

        # Get gradients of the loss with respect to trainable variables
        grads = tape.gradient(loss_value, self.model.trainable_weights)

        # Map structural layer gradients to compute their L2 Norms
        for weight_ref, grad in zip(self.model.trainable_weights, grads):
            if grad is not None:
                layer_name = weight_ref.name.split(
                    '/')[0]  # Get base layer name
                # Track only weight kernels (ignore biases for simpler layer profiling)
                if 'bias' not in weight_ref.name:
                    l2_norm = np.linalg.norm(grad.numpy())
                    if layer_name in self.grad_history:
                        self.grad_history[layer_name].append(l2_norm)


# Instantiate our custom tracking callback
tracker = LandscapeAndGradientTracker(X_train_tf, y_train_tf)

print("Starting model training with callback hooks...")
# Train the model normally using Keras fit API
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=epochs,
    batch_size=32,
    callbacks=[tracker],
    verbose=1
)

#  LANDSCAPE COMPUTATION VIA PCA
weight_history_arr = np.array(tracker.weight_history)

# Project high-dimensional weights into 2D spaces using PCA
pca = PCA(n_components=2)
pca_trajectory = pca.fit_transform(weight_history_arr)

x_min, x_max = pca_trajectory[:, 0].min() - 1, pca_trajectory[:, 0].max() + 1
y_min, y_max = pca_trajectory[:, 1].min() - 1, pca_trajectory[:, 1].max() + 1
grid_x, grid_y = np.meshgrid(np.linspace(
    x_min, x_max, 25), np.linspace(y_min, y_max, 25))

# Save the final optimal parameters before mutating weights over the grid
final_trained_weights = get_flat_weights(model)
grid_loss = np.zeros(grid_x.shape)

print("Computing loss profile over the 2D landscape mesh grid...")
for i in range(grid_x.shape[0]):
    for j in range(grid_x.shape[1]):
        # Reconstruct high-dimensional weights back from coordinates
        flat_w = pca.inverse_transform(np.array([grid_x[i, j], grid_y[i, j]]))
        set_flat_weights(model, flat_w)

        # Evaluate model prediction performance at this coordinate
        preds = model.predict(X_train, verbose=0)
        bce = tf.keras.losses.binary_crossentropy(y_train, preds.flatten())
        grid_loss[i, j] = tf.reduce_mean(bce).numpy()

# Safe-restore your model weights back to its final optimized state
set_flat_weights(model, final_trained_weights)

# graph
plt.figure(figsize=(15, 6))
gs = gridspec.GridSpec(1, 2, wspace=0.3)

# Loss Landscape Profile Map
ax0 = plt.subplot(gs[0, 0])
contour = ax0.contourf(grid_x, grid_y, grid_loss, levels=35,
                       cmap='contourf' if 'contourf' in plt.colormaps() else 'viridis')
plt.colorbar(contour, ax=ax0, label='Loss Magnitude')
ax0.plot(pca_trajectory[:, 0], pca_trajectory[:, 1], color='red',
         linestyle='-', marker='o', markersize=3, label='Gradient Descent Path')
ax0.scatter(pca_trajectory[0, 0], pca_trajectory[0, 1], color='white',
            marker='*', s=180, zorder=5, label='Initialization')
ax0.scatter(pca_trajectory[-1, 0], pca_trajectory[-1, 1],
            color='cyan', marker='X', s=150, zorder=5, label='Optimal State')
ax0.set_title("Loss Landscape via PCA Optimization Path")
ax0.set_xlabel("PCA Direction Vector 1")
ax0.set_ylabel("PCA Direction Vector 2")
ax0.legend()

# Subplot 2: Gradient Flow Track Chart
ax1 = plt.subplot(gs[0, 1])
ax1.plot(tracker.grad_history['dense_1'],
         label='Layer 1 (dense_1)', linewidth=2)
ax1.plot(tracker.grad_history['dense_2'],
         label='Layer 2 (dense_2)', linewidth=2)
ax1.plot(tracker.grad_history['output'],
         label='Output Layer (output)', linewidth=2)
ax1.set_title("Gradient Flow Norm Analysis across Epochs")
ax1.set_xlabel("Epoch Step")
ax1.set_ylabel("L2 Gradient Norm Velocity ($|\\nabla W|$)")
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend()

plt.suptitle("Neural Network Dynamic Training Evaluation Dashboard",
             fontsize=14, fontweight='bold', y=0.98)
plt.show()
