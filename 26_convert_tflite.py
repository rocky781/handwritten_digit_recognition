"""
Convert model to TensorFlow Lite for mobile deployment.
"""

import tensorflow as tf
from tensorflow import keras

print("Loading model...")
model = keras.models.load_model('improved_model.keras')

print("Converting to TensorFlow Lite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

print("Saving TensorFlow Lite model...")
with open('digit_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("TensorFlow Lite model saved to digit_model.tflite")
