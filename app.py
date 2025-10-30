from flask import Flask, render_template, Response, jsonify, request
import cv2
import tensorflow as tf
import numpy as np
import os
import base64
import io
from PIL import Image
import time

app = Flask(__name__)

class WebWasteClassifier:
    def __init__(self, model_path):
        # Load model
        self.model = tf.keras.models.load_model(model_path)
        
        # Your 9 waste classes
        self.class_names = [
            'FoodOrganics', 'Glass', 'Metal', 'MiscellaneousTrash', 
            'Paper', 'Plastic', 'TextileTrash', 'Vegetation', 'Cardboard'
        ]
        
        # Recycling info
        self.recycling_info = {
            'FoodOrganics': 'COMPOST',
            'Glass': 'RECYCLABLE',
            'Metal': 'RECYCLABLE', 
            'MiscellaneousTrash': 'LANDFILL',
            'Paper': 'RECYCLABLE',
            'Plastic': 'RECYCLABLE',
            'TextileTrash': 'SPECIAL DISPOSAL',
            'Vegetation': 'COMPOST',
            'Cardboard': 'RECYCLABLE'
        }
        
        # Colors for UI
        self.colors = {
            'FoodOrganics': '#8B4513',
            'Glass': '#00FFFF', 
            'Metal': '#C0C0C0',
            'MiscellaneousTrash': '#800080',
            'Paper': '#FFFFFF',
            'Plastic': '#FF0000',
            'TextileTrash': '#FFA500',
            'Vegetation': '#008000',
            'Cardboard': '#D2B48C'
        }
        
        self.camera = None
        self.last_prediction = None
        self.last_confidence = 0
        self.last_recycling = ""
        self.is_camera_active = False

    def preprocess_image(self, image):
        """Preprocess image for prediction"""
        img = cv2.resize(image, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)
        return img

    def predict_waste(self, image):
        """Predict waste from image"""
        processed_image = self.preprocess_image(image)
        predictions = self.model.predict(processed_image, verbose=0)
        
        confidence = float(np.max(predictions[0]))
        class_id = int(np.argmax(predictions[0]))
        class_name = self.class_names[class_id]
        recycling = self.recycling_info.get(class_name, 'UNKNOWN')
        color = self.colors.get(class_name, '#FFFFFF')
        
        # Get top 3 predictions
        top_3_indices = np.argsort(predictions[0])[-3:][::-1]
        top_3 = [
            {
                'class': self.class_names[i],
                'confidence': float(predictions[0][i]),
                'color': self.colors.get(self.class_names[i], '#FFFFFF')
            }
            for i in top_3_indices
        ]
        
        return {
            'prediction': class_name,
            'confidence': confidence,
            'recycling': recycling,
            'color': color,
            'top_predictions': top_3
        }

    def start_camera(self):
        """Start camera capture"""
        if self.camera is None or not self.camera.isOpened():
            self.camera = cv2.VideoCapture(0)
            self.is_camera_active = True

    def stop_camera(self):
        """Stop camera capture"""
        if self.camera is not None:
            self.camera.release()
            self.camera = None
            self.is_camera_active = False

    def get_camera_frame(self):
        """Get frame from camera and make prediction"""
        if self.camera is None or not self.camera.isOpened():
            return None, None
        
        ret, frame = self.camera.read()
        if not ret:
            return None, None
        
        # Flip frame horizontally
        frame = cv2.flip(frame, 1)
        
        # Make prediction
        result = self.predict_waste(frame)
        self.last_prediction = result['prediction']
        self.last_confidence = result['confidence']
        self.last_recycling = result['recycling']
        
        # Encode frame to JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        return frame_bytes, result

# Initialize classifier
model_path = "trained_model/final_waste_model.h5"
classifier = WebWasteClassifier(model_path)

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    """Start camera"""
    try:
        classifier.start_camera()
        return jsonify({'status': 'success', 'message': 'Camera started'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    """Stop camera"""
    try:
        classifier.stop_camera()
        return jsonify({'status': 'success', 'message': 'Camera stopped'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    def generate_frames():
        while classifier.is_camera_active:
            frame_bytes, prediction_result = classifier.get_camera_frame()
            if frame_bytes is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.1)  # Control frame rate
    
    return Response(generate_frames(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_prediction')
def get_prediction():
    """Get current prediction data"""
    if classifier.last_prediction:
        return jsonify({
            'prediction': classifier.last_prediction,
            'confidence': classifier.last_confidence,
            'recycling': classifier.last_recycling,
            'color': classifier.colors.get(classifier.last_prediction, '#FFFFFF'),
            'timestamp': time.time()
        })
    else:
        return jsonify({
            'prediction': 'No detection',
            'confidence': 0,
            'recycling': '',
            'color': '#666666',
            'timestamp': time.time()
        })

@app.route('/upload_image', methods=['POST'])
def upload_image():
    """Handle image upload and prediction"""
    try:
        if 'image' not in request.files:
            return jsonify({'status': 'error', 'message': 'No image uploaded'})
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'No file selected'})
        
        # Read image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Make prediction
        result = classifier.predict_waste(image)
        
        return jsonify({
            'status': 'success',
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'recycling': result['recycling'],
            'color': result['color'],
            'top_predictions': result['top_predictions']
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/get_class_info')
def get_class_info():
    """Get information about all waste classes"""
    classes_info = []
    for class_name in classifier.class_names:
        classes_info.append({
            'name': class_name,
            'recycling': classifier.recycling_info.get(class_name, 'UNKNOWN'),
            'color': classifier.colors.get(class_name, '#FFFFFF')
        })
    
    return jsonify(classes_info)

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('trained_model', exist_ok=True)
    
    print("🚀 Starting Smart Waste Classification Web Server...")
    print("📋 Available at: http://localhost:5000")
    print("🎮 Features:")
    print("   - Live camera detection")
    print("   - Image upload")
    print("   - Real-time predictions")
    print("   - Recycling information")
    
    app.run(host='0.0.0.0', port=5008, debug=True)