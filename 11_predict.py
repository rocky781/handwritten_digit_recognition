"""
Predict digits using trained model.
This script demonstrates how to use the trained model for predictions.
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

print("Loading data and model...")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0

model = keras.models.load_model('improved_model.keras')

print("\nMaking predictions on test set...")
predictions = model.predict(x_test_scaled, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print(f"First 10 predictions: {predicted_labels[:10]}")
print(f"First 10 actual labels: {y_test[:10]}")

correct = np.sum(predicted_labels == y_test)
total = len(y_test)
accuracy = correct / total

print(f"\nPrediction accuracy: {accuracy:.4f}")

plt.figure(figsize=(10, 10))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_test[i], cmap='gray')
    pred = predicted_labels[i]
    actual = y_test[i]
    color = 'green' if pred == actual else 'red'
    plt.title(f'Pred: {pred}, Actual: {actual}', color=color)
    plt.axis('off')
plt.suptitle('Prediction Results (Green=Correct, Red=Wrong)')
plt.tight_layout()
plt.savefig('prediction_samples.png', dpi=100)
plt.close()

print("\nPrediction visualization saved to prediction_samples.png")
