"""
Model evaluation metrics and analysis.
Provides detailed metrics for model performance.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
from tensorflow import keras

def compute_metrics(y_true, y_pred):
    """Compute comprehensive metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def analyze_model(model_path='improved_model.keras'):
    """Analyze model performance in detail."""
    print("Loading model and data...")
    model = keras.models.load_model(model_path)
    
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test_scaled = x_test.reshape(len(x_test), 784).astype('float32') / 255.0
    
    predictions = model.predict(x_test_scaled, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    
    metrics = compute_metrics(y_test, y_pred)
    
    print("\nModel Performance Metrics:")
    print("-" * 40)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return metrics, cm

if __name__ == "__main__":
    analyze_model()
