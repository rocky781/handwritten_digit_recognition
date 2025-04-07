# Handwritten Digit Recognition

A deep learning project to recognize handwritten digits (0-9) using the MNIST dataset with TensorFlow and Keras.

## Project Overview

This project implements a neural network to classify handwritten digits from the MNIST dataset. The project demonstrates the progression from simple neural networks to optimized deep learning models.

## Dataset

The MNIST dataset contains 70,000 handwritten digit images:
- Training set: 60,000 images
- Test set: 10,000 images
- Image size: 28x28 pixels
- Classes: 10 (digits 0-9)

## Project Structure

| File | Description |
|------|-------------|
| 1_load_dataset.py | Load and explore MNIST dataset |
| 2_scale_data.py | Scale pixel values to 0-1 range |
| 3_flatten_data.py | Flatten 2D images to 1D arrays |
| 4_simple_model.py | Build simple neural network (no hidden layer) |
| 5_train_simple_model.py | Train simple model |
| 6_model_with_hidden_layer.py | Build model with hidden layer |
| 7_train_hidden_layer.py | Train model with hidden layer |
| 8_model_flatten_layer.py | Build model using Keras Flatten layer |
| 9_confusion_matrix.py | Generate confusion matrix visualization |
| 10_improved_model.py | Improved model with dropout |
| 11_predict.py | Make predictions with trained model |
| 12_final_model.py | Optimized final model with best accuracy |

## Model Architecture

### Simple Model (Baseline)
- Input: 784 neurons (flattened 28x28)
- Output: 10 neurons (digits 0-9)
- Activation: Sigmoid
- Accuracy: ~92%

### Model with Hidden Layer
- Input: 784 neurons
- Hidden Layer: 100 neurons (ReLU)
- Output: 10 neurons (Softmax)
- Accuracy: ~97%

### Optimized Model
- Input: 784 neurons
- Hidden Layer 1: 512 neurons (ReLU) + BatchNorm + Dropout(0.4)
- Hidden Layer 2: 256 neurons (ReLU) + BatchNorm + Dropout(0.4)
- Hidden Layer 3: 128 neurons (ReLU) + BatchNorm + Dropout(0.3)
- Hidden Layer 4: 64 neurons (ReLU)
- Output: 10 neurons (Softmax)
- **Accuracy: 98%+**

## Requirements

```bash
pip install -r requirements.txt
```

## Running the Project

```bash
# Train and evaluate the final optimized model
python 12_final_model.py

# Make predictions
python 11_predict.py

# Generate confusion matrix
python 9_confusion_matrix.py
```

## Results

- **Test Accuracy**: 98%+
- **Training Time**: ~5 minutes on CPU
- **Model Size**: ~10MB

## Key Concepts Learned

1. Neural network fundamentals
2. Dense layers and fully connected networks
3. Activation functions (Sigmoid, ReLU, Softmax)
4. Data preprocessing and normalization
5. Overfitting and regularization (Dropout)
6. Batch Normalization
7. Model evaluation with confusion matrix
8. Early stopping and learning rate reduction

## Author

Rakesh_A_RATHINAM_ARTS

## License

MIT
