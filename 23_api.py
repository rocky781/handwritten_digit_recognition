"""
Web service for digit prediction using Flask.
Provides an API endpoint for real-time predictions.
"""

from flask import Flask, request, jsonify
import numpy as np
from tensorflow import keras

app = Flask(__name__)

print("Loading model...")
model = keras.models.load_model('improved_model.keras')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    
    image = np.array(data['image']).reshape(1, 784).astype('float32') / 255.0
    
    predictions = model.predict(image, verbose=0)
    predicted_digit = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0]))
    
    return jsonify({
        'digit': predicted_digit,
        'confidence': confidence,
        'probabilities': predictions[0].tolist()
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
