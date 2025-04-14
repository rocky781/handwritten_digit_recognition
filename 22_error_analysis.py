"""
Error analysis script.
Analyzes misclassified digits to understand model weaknesses.
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.metrics import confusion_matrix

print("Loading model and data...")
model = keras.models.load_model('improved_model.keras')

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0

predictions = model.predict(x_test_scaled, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

errors = predicted_labels != y_test
error_indices = np.where(errors)[0]

print(f"Total errors: {len(error_indices)} out of {len(y_test)}")
print(f"Error rate: {len(error_indices) / len(y_test) * 100:.2f}%")

error_distribution = confusion_matrix(y_test, y_test)[np.unique(y_test[errors])]
print("\nError distribution by digit:")
for digit in np.unique(y_test[errors]):
    count = np.sum(y_test[errors] == digit)
    print(f"  Digit {digit}: {count} errors")

plt.figure(figsize=(10, 10))
for i in range(min(9, len(error_indices))):
    idx = error_indices[i]
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_test[idx], cmap='gray')
    plt.title(f'True: {y_test[idx]}, Pred: {predicted_labels[idx]}')
    plt.axis('off')
plt.suptitle('Misclassified Digits')
plt.tight_layout()
plt.savefig('misclassified_digits.png', dpi=100)
plt.close()

print("\nMisclassified digits visualization saved to misclassified_digits.png")
