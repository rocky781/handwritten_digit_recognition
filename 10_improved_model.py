"""
Improved neural network model with better architecture.
Uses multiple hidden layers, dropout for regularization, and more epochs.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("Loading data...")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train_scaled = x_train.reshape(len(x_train), 784).astype('float32') / 255.0
x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0

print(f"Training samples: {len(x_train)}")
print(f"Test samples: {len(x_test)}")

print("\nBuilding improved neural network...")

model = keras.Sequential([
    layers.Dense(256, input_shape=(784,), activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    min_lr=0.0001
)

print("\nTraining improved model...")
history = model.fit(
    x_train_scaled, y_train,
    epochs=15,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(x_test_scaled, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")

model.save('improved_model.keras')
print("\nModel saved to improved_model.keras")
