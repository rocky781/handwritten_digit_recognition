"""
Data preprocessing script.
Scales the pixel values from 0-255 to 0-1 range.
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np

print("Loading dataset...")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print(f"Before scaling - x_train min: {x_train.min()}, max: {x_train.max()}")

x_train_scaled = x_train / 255.0
x_test_scaled = x_test / 255.0

print(f"After scaling - x_train min: {x_train_scaled.min()}, max: {x_train_scaled.max()}")

print("\nData scaled successfully!")
print(f"Training set shape: {x_train_scaled.shape}")
print(f"Test set shape: {x_test_scaled.shape}")
