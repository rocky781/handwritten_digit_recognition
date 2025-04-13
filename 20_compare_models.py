"""
Compare different model architectures.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

def create_baseline_model():
    model = keras.Sequential([
        layers.Dense(10, input_shape=(784,), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def create_single_hidden_model():
    model = keras.Sequential([
        layers.Dense(100, input_shape=(784,), activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def create_deep_model():
    model = keras.Sequential([
        layers.Dense(256, input_shape=(784,), activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

print("Loading data...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train_scaled = x_train.reshape(len(x_train), 784).astype('float32') / 255.0
x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0

models = {
    'Baseline': create_baseline_model(),
    'Single Hidden': create_single_hidden_model(),
    'Deep': create_deep_model()
}

print("\nTraining and evaluating models...")
results = {}

for name, model in models.items():
    print(f"\n{name} model:")
    model.fit(x_train_scaled, y_train, epochs=3, verbose=0)
    loss, acc = model.evaluate(x_test_scaled, y_test, verbose=0)
    results[name] = acc
    print(f"  Test accuracy: {acc:.4f}")

print("\n" + "=" * 40)
print("Model Comparison Results:")
print("=" * 40)
for name, acc in results.items():
    print(f"{name}: {acc:.4f}")
