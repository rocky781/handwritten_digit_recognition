"""
Flatten the 28x28 images into 784-dimensional vectors.
This converts 2D image arrays to 1D arrays for the neural network.
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np

print("Loading dataset...")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train_flat = x_train.reshape(len(x_train), 784)
x_test_flat = x_test.reshape(len(x_test), 784)

print(f"Original training shape: {x_train.shape}")
print(f"Flattened training shape: {x_train_flat.shape}")
print(f"Original test shape: {x_test.shape}")
print(f"Flattened test shape: {x_test_flat.shape}")

x_train_scaled = x_train_flat / 255.0
x_test_scaled = x_test_flat / 255.0

print(f"\nScaled data - min: {x_train_scaled.min()}, max: {x_train_scaled.max()}")
print("\nData flattened and scaled successfully!")
