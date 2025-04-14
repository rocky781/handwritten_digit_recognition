"""
Hyperparameter tuning script.
Tests different configurations to find optimal parameters.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

print("Loading data...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train_scaled = x_train.reshape(len(x_train), 784).astype('float32') / 255.0
x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0

configs = [
    {'hidden': 64, 'lr': 0.001, 'batch': 32},
    {'hidden': 128, 'lr': 0.001, 'batch': 64},
    {'hidden': 256, 'lr': 0.001, 'batch': 128},
    {'hidden': 128, 'lr': 0.01, 'batch': 64},
]

print("\nTesting different configurations...")
results = []

for i, config in enumerate(configs):
    print(f"\nConfig {i+1}: {config}")
    
    model = keras.Sequential([
        layers.Dense(config['hidden'], input_shape=(784,), activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config['lr']),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.fit(x_train_scaled, y_train, epochs=2, batch_size=config['batch'], verbose=0)
    loss, acc = model.evaluate(x_test_scaled, y_test, verbose=0)
    
    results.append({'config': config, 'accuracy': acc})
    print(f"  Accuracy: {acc:.4f}")

best = max(results, key=lambda x: x['accuracy'])
print(f"\nBest configuration: {best['config']}")
print(f"Best accuracy: {best['accuracy']:.4f}")
