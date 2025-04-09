"""
Final optimized model for handwritten digit recognition.
Uses batch normalization, deeper architecture, and longer training for best accuracy.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

print("=" * 60)
print("HANDWRITTEN DIGIT RECOGNITION - OPTIMIZED MODEL")
print("=" * 60)

print("\n[1/5] Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train_scaled = x_train.reshape(len(x_train), 784).astype('float32') / 255.0
x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0

print(f"Training samples: {len(x_train)}")
print(f"Test samples: {len(x_test)}")
print(f"Image dimensions: 28x28")
print(f"Classes: 10 (digits 0-9)")

print("\n[2/5] Building optimized neural network architecture...")

model = keras.Sequential([
    layers.Dense(512, input_shape=(784,), activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.summary()

print("\n[3/5] Compiling model...")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=0.00001,
        verbose=1
    )
]

print("\n[4/5] Training model...")
history = model.fit(
    x_train_scaled, y_train,
    epochs=20,
    batch_size=128,
    validation_split=0.1,
    callbacks=callbacks,
    verbose=1
)

print("\n[5/5] Evaluating on test set...")
test_loss, test_acc = model.evaluate(x_test_scaled, y_test, verbose=0)

print("\n" + "=" * 60)
print(f"FINAL TEST ACCURACY: {test_acc * 100:.2f}%")
print("=" * 60)

model.save('digit_recognition_model.keras')
print("\nModel saved to digit_recognition_model.keras")

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=100)
plt.close()

print("Training history saved to training_history.png")
