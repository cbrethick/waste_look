import cv2
import tensorflow as tf
import numpy as np
import os

class SimpleWasteClassifier:
    def __init__(self, model_path):
        # Load your trained model
        self.model = tf.keras.models.load_model(model_path)
        
        # Your 9 waste classes
        self.class_names = [
            'FoodOrganics', 'Glass', 'Metal', 'MiscellaneousTrash', 
            'Paper', 'Plastic', 'TextileTrash', 'Vegetation', 'Cardboard'
        ]
        
        # Colors for each class
        self.colors = {
            'FoodOrganics': (139, 69, 19),    # Brown
            'Glass': (0, 255, 255),           # Cyan
            'Metal': (192, 192, 192),         # Silver
            'MiscellaneousTrash': (128, 0, 128), # Purple
            'Paper': (255, 255, 255),         # White
            'Plastic': (255, 0, 0),           # Red
            'TextileTrash': (255, 165, 0),    # Orange
            'Vegetation': (0, 128, 0),        # Green
            'Cardboard': (210, 180, 140)      # Tan
        }
        
        # Recycling info
        self.recycling_info = {
            'FoodOrganics': 'COMPOST',
            'Glass': 'RECYCLABLE',
            'Metal': 'RECYCLABLE', 
            'MiscellaneousTrash': 'LANDFILL',
            'Paper': 'RECYCLABLE',
            'Plastic': 'RECYCLABLE',
            'TextileTrash': 'SPECIAL',
            'Vegetation': 'COMPOST',
            'Cardboard': 'RECYCLABLE'
        }

    def preprocess_frame(self, frame):
        """Prepare frame for prediction"""
        img = cv2.resize(frame, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)
        return img

    def predict_waste(self, frame):
        """Get waste prediction"""
        processed_frame = self.preprocess_frame(frame)
        predictions = self.model.predict(processed_frame, verbose=0)
        
        confidence = np.max(predictions[0])
        class_id = np.argmax(predictions[0])
        class_name = self.class_names[class_id]
        
        return class_name, confidence

    def run_detection(self):
        """Main function - clean and simple"""
        # Open camera
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Cannot access camera")
            return
        
        print("🚀 Smart Waste Classification Started!")
        print("📷 Camera feed active - Show waste objects to camera")
        print("🎮 Press 'Q' to quit")
        
        while True:
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Cannot read frame")
                break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Get prediction
            prediction, confidence = self.predict_waste(frame)
            color = self.colors.get(prediction, (255, 255, 255))
            recycling = self.recycling_info.get(prediction, 'UNKNOWN')
            
            # Draw simple display
            self.draw_simple_display(frame, prediction, confidence, recycling, color)
            
            # Show frame
            cv2.imshow('♻️ Waste Classification - Press Q to quit', frame)
            
            # Exit on 'Q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Application closed")

    def draw_simple_display(self, frame, prediction, confidence, recycling, color):
        """Clean, simple display of prediction"""
        height, width = frame.shape[:2]
        
        # Main prediction box (top center)
        main_text = f"{prediction} - {confidence:.1%}"
        cv2.rectangle(frame, (width//2 - 200, 20), (width//2 + 200, 80), color, -1)
        cv2.putText(frame, main_text, (width//2 - 180, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
        
        # Recycling info (bottom center)
        recycle_text = f"Disposal: {recycling}"
        cv2.rectangle(frame, (width//2 - 150, height - 60), (width//2 + 150, height - 20), (50, 50, 50), -1)
        cv2.putText(frame, recycle_text, (width//2 - 140, height - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Confidence bar (center)
        bar_width = 300
        bar_height = 20
        bar_x = width//2 - bar_width//2
        bar_y = height//2
        
        # Background bar
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        
        # Confidence fill
        confidence_width = int(bar_width * confidence)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + confidence_width, bar_y + bar_height), color, -1)
        
        # Confidence text
        confidence_text = f"Confidence: {confidence:.1%}"
        cv2.putText(frame, confidence_text, (bar_x, bar_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def main():
    # Model path - change if different
    model_path = "trained_model/final_waste_model.h5"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Please train the model first using: python model_training.py")
        return
    
    print("🔄 Loading waste classification model...")
    classifier = SimpleWasteClassifier(model_path)
    print("✅ Model loaded successfully!")
    
    # Start detection
    classifier.run_detection()

if __name__ == "__main__":
    main()