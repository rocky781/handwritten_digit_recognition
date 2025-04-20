"""
Generate predictions and create confusion matrix visualization.
This helps visualize where the model makes mistakes.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

print("Loading data...")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train_scaled = x_train.reshape(len(x_train), 784).astype('float32') / 255.0
x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0

print("\nBuilding and training model...")

model = keras.Sequential([
    layers.Dense(100, input_shape=(784,), activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(x_train_scaled, y_train, epochs=5, verbose=0)

print("\nMaking predictions...")
y_pred = model.predict(x_test_scaled, verbose=0)
y_pred_labels = np.argmax(y_pred, axis=1)

cm = confusion_matrix(y_test, y_pred_labels)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Handwritten Digit Recognition')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=100)
plt.close()

print("Confusion matrix saved to confusion_matrix.png")

total = np.sum(cm)
correct = np.trace(cm)
accuracy = correct / total
print(f"\nOverall accuracy from confusion matrix: {accuracy:.4f}")
