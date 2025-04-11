"""
Test script to verify all components work correctly.
"""

import sys
import numpy as np
from tensorflow import keras

def test_data_loading():
    """Test that data loads correctly."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    assert len(x_train) == 60000
    assert len(x_test) == 10000
    print("Data loading: PASSED")

def test_data_preprocessing():
    """Test data preprocessing."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train_scaled = x_train.reshape(len(x_train), 784).astype('float32') / 255.0
    assert x_train_scaled.min() >= 0.0
    assert x_train_scaled.max() <= 1.0
    print("Data preprocessing: PASSED")

def test_model_loading():
    """Test that model loads correctly."""
    try:
        model = keras.models.load_model('improved_model.keras')
        assert model is not None
        print("Model loading: PASSED")
    except Exception as e:
        print(f"Model loading: FAILED - {e}")

def test_prediction():
    """Test prediction functionality."""
    model = keras.models.load_model('improved_model.keras')
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0
    
    predictions = model.predict(x_test_scaled[:1], verbose=0)
    assert predictions.shape == (1, 10)
    print("Prediction: PASSED")

if __name__ == "__main__":
    print("Running tests...")
    test_data_loading()
    test_data_preprocessing()
    test_model_loading()
    test_prediction()
    print("\nAll tests completed!")
