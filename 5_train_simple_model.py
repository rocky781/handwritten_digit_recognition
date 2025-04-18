"""
Train the simple neural network model.
This model has no hidden layers and serves as a baseline.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

print("Loading and preparing data...")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train_flat = x_train.reshape(len(x_train), 784).astype('float32') / 255.0
x_test_flat = x_test.reshape(len(x_test), 784).astype('float32') / 255.0

print(f"Training samples: {x_train_flat.shape[0]}")
print(f"Test samples: {x_test_flat.shape[0]}")

print("\nBuilding simple neural network model...")

model = keras.Sequential([
    layers.Dense(10, input_shape=(784,), activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nTraining the model...")
history = model.fit(
    x_train_flat, y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(x_test_flat, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")

model.save('simple_model.keras')
print("\nModel saved to simple_model.keras")
