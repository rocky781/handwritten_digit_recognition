"""
Load and explore the MNIST handwritten digit dataset.
This script loads the dataset from Keras and displays basic information.
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

print("Loading MNIST dataset...")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print(f"Number of training samples: {x_train.shape[0]}")
print(f"Number of test samples: {x_test.shape[0]}")
print(f"Image shape: {x_train.shape[1:]}")

print(f"\nTraining data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")

print(f"\nFirst 5 labels: {y_train[:5]}")
print(f"Unique labels: {np.unique(y_train)}")

plt.figure(figsize=(10, 10))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(f'Label: {y_train[i]}')
    plt.axis('off')
plt.suptitle('Sample Handwritten Digits from Training Set')
plt.tight_layout()
plt.savefig('sample_digits.png', dpi=100)
plt.close()

print("\nSample visualization saved to sample_digits.png")
print("Dataset loaded successfully!")
