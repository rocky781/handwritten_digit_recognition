"""
Build a simple neural network model without hidden layers.
This is a basic neural network with only input and output layers.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("Building simple neural network model...")

model = keras.Sequential([
    layers.Dense(10, input_shape=(784,), activation='sigmoid')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel compiled successfully!")
print(f"Optimizer: adam")
print(f"Loss: sparse_categorical_crossentropy")
print(f"Metrics: accuracy")
