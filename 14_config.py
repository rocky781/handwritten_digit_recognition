"""
Training configuration and constants.
Centralized configuration for the digit recognition project.
"""

IMG_HEIGHT = 28
IMG_WIDTH = 28
NUM_CLASSES = 10

TRAIN_SIZE = 60000
TEST_SIZE = 10000

BATCH_SIZE = 128
EPOCHS = 15
LEARNING_RATE = 0.001

HIDDEN_LAYER_SIZES = [512, 256, 128, 64]
DROPOUT_RATES = [0.4, 0.4, 0.3, 0.0]

OPTIMIZER = 'adam'
LOSS_FUNCTION = 'sparse_categorical_crossentropy'
METRICS = ['accuracy']

MODEL_PATHS = {
    'simple': 'simple_model.keras',
    'hidden_layer': 'model_with_hidden_layer.keras',
    'improved': 'improved_model.keras',
    'final': 'digit_recognition_model.keras'
}

DATA_PATH = 'mnist.npz'
