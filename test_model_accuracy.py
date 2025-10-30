import tensorflow as tf
import numpy as np
import cv2
import os
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def test_model_accuracy():
    # Load model
    model_path = "trained_model/final_waste_model.h5"
    if not os.path.exists(model_path):
        print("❌ Model not found! Train first.")
        return
    
    model = tf.keras.models.load_model(model_path)
    
    # Your classes
    class_names = ['FoodOrganics', 'Glass', 'Metal', 'MiscellaneousTrash', 
                   'Paper', 'Plastic', 'TextileTrash', 'Vegetation', 'Cardboard']
    
    print("🧪 Testing Model on Validation Data...")
    
    # Load test images from each class
    test_images = []
    test_labels = []
    
    for class_idx, class_name in enumerate(class_names):
        class_dir = f"dataset/{class_name}"
        if not os.path.exists(class_dir):
            continue
            
        # Take 20 images from each class for testing
        image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:20]
        
        for img_file in image_files:
            img_path = os.path.join(class_dir, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (224, 224))
                img = img.astype('float32') / 255.0
                
                test_images.append(img)
                test_labels.append(class_idx)
    
    if not test_images:
        print("❌ No test images found!")
        return
    
    test_images = np.array(test_images)
    test_labels = np.array(test_labels)
    
    # Make predictions
    predictions = model.predict(test_images, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Calculate accuracy
    accuracy = np.mean(predicted_classes == test_labels)
    print(f"📊 Test Accuracy: {accuracy:.2%}")
    
    # Show predictions distribution
    unique, counts = np.unique(predicted_classes, return_counts=True)
    print("\n📈 Prediction Distribution:")
    for class_idx, count in zip(unique, counts):
        print(f"   {class_names[class_idx]}: {count} times")
    
    # Test single image from each class
    print("\n🔍 Testing one image from each class:")
    for class_idx, class_name in enumerate(class_names):
        class_dir = f"dataset/{class_name}"
        if os.path.exists(class_dir):
            image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if image_files:
                test_img_path = os.path.join(class_dir, image_files[0])
                test_single_image(model, test_img_path, class_name, class_names)

def test_single_image(model, image_path, true_class, class_names):
    img = cv2.imread(image_path)
    if img is None:
        return
        
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    
    prediction = model.predict(img, verbose=0)
    predicted_class = class_names[np.argmax(prediction[0])]
    confidence = np.max(prediction[0])
    
    print(f"   {true_class} → Predicted: {predicted_class} ({confidence:.2%})")

if __name__ == "__main__":
    test_model_accuracy()