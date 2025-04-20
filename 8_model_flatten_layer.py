"""
Build model using Keras Flatten layer.
This eliminates the need to manually flatten the input images.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("Building neural network with Flatten layer...")

model = keras.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(100, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel compiled successfully!")
