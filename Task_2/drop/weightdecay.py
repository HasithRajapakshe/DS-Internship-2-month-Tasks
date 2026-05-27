import keras
from keras.models import Sequential
from keras.layers import Dense, Input


def train_with_weight_decay(x_train, x_test, y_train, y_test, epochs=100, lr=0.01):
    model = Sequential([
        Input(shape=(3,)),
        Dense(8, activation='relu',
              kernel_regularizer=keras.regularizers.l2(0.01)),
        Dense(4, activation='relu',
              kernel_regularizer=keras.regularizers.l2(0.01)),
        Dense(1, activation='sigmoid')
    ], name="With_WeightDecay")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=32,
        verbose=0
    )

    _, accuracy = model.evaluate(x_test, y_test, verbose=0)
    return history.history['loss'], accuracy * 100
