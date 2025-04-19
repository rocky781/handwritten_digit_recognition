"""
Build neural network with a hidden layer.
Adding a hidden layer with ReLU activation improves accuracy significantly.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("Building neural network with hidden layer...")

model = keras.Sequential([
    layers.Dense(100, input_shape=(784,), activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel compiled successfully!")
