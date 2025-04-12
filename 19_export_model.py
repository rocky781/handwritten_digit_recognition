"""
Save model in different formats for deployment.
"""

import tensorflow as tf
from tensorflow import keras

print("Loading model...")
model = keras.models.load_model('improved_model.keras')

print("Saving in different formats...")

model.save('digit_model.h5')
print("Saved as H5: digit_model.h5")

model.save('digit_model_tf')
print("Saved as TensorFlow SavedModel: digit_model_tf")

print("\nAll model formats saved successfully!")
