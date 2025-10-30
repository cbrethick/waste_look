import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

def create_proper_model():
    """Create a properly balanced CNN model"""
    model = keras.Sequential([
        # First block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Second block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Third block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Fourth block
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(9, activation='softmax')  # 9 classes
    ])
    
    # Use a lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def load_and_balance_data():
    """Load data and handle class imbalance"""
    classes = ['FoodOrganics', 'Glass', 'Metal', 'MiscellaneousTrash', 
               'Paper', 'Plastic', 'TextileTrash', 'Vegetation', 'Cardboard']
    
    images = []
    labels = []
    class_counts = []
    
    print("📁 Loading dataset...")
    
    for class_idx, class_name in enumerate(classes):
        class_dir = f"dataset/{class_name}"
        if not os.path.exists(class_dir):
            print(f"⚠️ Missing: {class_name}")
            continue
            
        image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        class_counts.append(len(image_files))
        
        print(f"   {class_name}: {len(image_files)} images")
        
        # Load all images for this class
        for img_file in image_files[:500]:  # Limit to 500 per class to balance
            img_path = os.path.join(class_dir, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (224, 224))
                img = img.astype('float32') / 255.0
                
                images.append(img)
                labels.append(class_idx)
    
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"\n📊 Total images: {len(images)}")
    
    # Calculate class weights to handle imbalance
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(labels),
        y=labels
    )
    class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
    
    print("⚖️ Class weights:", class_weight_dict)
    
    return images, labels, class_weight_dict

def train_proper_model():
    """Train model with proper settings"""
    # Create output directory
    os.makedirs('proper_model', exist_ok=True)
    
    # Load data
    X, y, class_weights = load_and_balance_data()
    
    if len(X) == 0:
        print("❌ No images found! Check your dataset structure.")
        return
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"🎯 Training samples: {len(X_train)}")
    print(f"🎯 Validation samples: {len(X_val)}")
    
    # Create model
    model = create_proper_model()
    print("\n📋 Model Summary:")
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=15,
            restore_best_weights=True,
            monitor='val_accuracy',
            min_delta=0.001
        ),
        keras.callbacks.ReduceLROnPlateau(
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            monitor='val_loss'
        ),
        keras.callbacks.ModelCheckpoint(
            'proper_model/best_model.h5',
            save_best_only=True,
            monitor='val_accuracy'
        )
    ]
    
    print("\n🚀 Starting PROPER training...")
    
    # Train with class weights
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=50,
        validation_data=(X_val, y_val),
        class_weight=class_weights,  # Important for imbalanced data
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save('proper_model/final_proper_model.h5')
    print("💾 Model saved to: proper_model/final_proper_model.h5")
    
    # Plot results
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('proper_model/training_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Final evaluation
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n🎯 Final Validation Accuracy: {val_accuracy:.2%}")
    
    return model

if __name__ == "__main__":
    train_proper_model()