"""
Utility functions for the digit recognition project.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras

def load_and_preprocess_data():
    """Load MNIST dataset and preprocess it."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    x_train_scaled = x_train.reshape(len(x_train), 784).astype('float32') / 255.0
    x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0
    
    return (x_train_scaled, y_train), (x_test_scaled, y_test)

def create_model():
    """Create the improved neural network model."""
    model = keras.Sequential([
        keras.layers.Dense(512, input_shape=(784,), activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.4),
        keras.layers.Dense(256, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.4),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def evaluate_model(model, x_test, y_test):
    """Evaluate model on test data."""
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    return loss, accuracy

def predict_digit(model, image):
    """Predict digit from a single image."""
    image_scaled = image.reshape(1, 784).astype('float32') / 255.0
    predictions = model.predict(image_scaled, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    return predicted_class, confidence
