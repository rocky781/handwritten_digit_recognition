"""
Visualize training results and model performance.
Creates plots for accuracy, loss, and sample predictions.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow import keras

print("Loading model and data...")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

model = keras.models.load_model('improved_model.keras')

x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0

predictions = model.predict(x_test_scaled, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, predicted_labels))

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(x_test[i], cmap='gray')
    true_label = y_test[i]
    pred_label = predicted_labels[i]
    color = 'green' if true_label == pred_label else 'red'
    ax.set_title(f'True: {true_label}, Pred: {pred_label}', color=color)
    ax.axis('off')
plt.suptitle('Sample Predictions (Green=Correct, Red=Wrong)')
plt.tight_layout()
plt.savefig('sample_predictions.png', dpi=100)
plt.close()

print("\nVisualization saved to sample_predictions.png")
