import tensorflow as tf
import numpy as np
import cv2
import os

def test_trained_model():
    # Load your trained model
    model_path = "trained_model/final_waste_model.h5"
    
    if not os.path.exists(model_path):
        print("❌ Model not found! Please check the path.")
        return
    
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully!")
    
    # Test classes
    class_names = ['FoodOrganics', 'Glass', 'Metal', 'MiscellaneousTrash', 
                   'Paper', 'Plastic', 'TextileTrash', 'Vegetation', 'Cardboard']
    
    print(f"📋 Model is trained on {len(class_names)} classes:")
    for i, name in enumerate(class_names):
        print(f"   {i+1}. {name}")
    
    # Test with a sample image (if you have one)
    test_image_path = input("Enter path to a test image (or press Enter to skip): ").strip()
    
    if test_image_path and os.path.exists(test_image_path):
        # Load and preprocess test image
        img = cv2.imread(test_image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Make prediction
        predictions = model.predict(img, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        print(f"\n🎯 Prediction: {class_names[predicted_class]}")
        print(f"📊 Confidence: {confidence:.2%}")
        
        # Show top 3 predictions
        top_3_indices = np.argsort(predictions[0])[-3:][::-1]
        print("\n🏆 Top 3 Predictions:")
        for i, idx in enumerate(top_3_indices):
            print(f"   {i+1}. {class_names[idx]}: {predictions[0][idx]:.2%}")
    else:
        print("✅ Model is ready for real-time detection!")

if __name__ == "__main__":
    test_trained_model()