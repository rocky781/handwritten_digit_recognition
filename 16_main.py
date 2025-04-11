"""
Main entry point for the digit recognition project.
Provides a simple interface to train and use the model.
"""

from 15_utils import load_and_preprocess_data, create_model, evaluate_model, predict_digit
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras

def main():
    print("=" * 60)
    print("HANDWRITTEN DIGIT RECOGNITION")
    print("=" * 60)
    
    print("\nLoading data...")
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    
    print(f"Training samples: {len(x_train)}")
    print(f"Test samples: {len(x_test)}")
    
    print("\nCreating model...")
    model = create_model()
    
    print("\nTraining model...")
    model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=1)
    
    print("\nEvaluating model...")
    loss, accuracy = evaluate_model(model, x_test, y_test)
    print(f"Test accuracy: {accuracy:.4f}")
    
    print("\nMaking sample prediction...")
    sample_image = x_test[0]
    predicted, confidence = predict_digit(model, sample_image)
    print(f"Predicted: {predicted}, Confidence: {confidence:.4f}")
    
    print("\nDone!")

if __name__ == "__main__":
    main()
