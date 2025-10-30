import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

class AdvancedWasteClassifier:
    def __init__(self, img_height=224, img_width=224):
        self.img_height = img_height
        self.img_width = img_width
        # Your 9 specific classes
        self.class_names = [
            'FoodOrganics', 'Glass', 'Metal', 'MiscellaneousTrash', 
            'Paper', 'Plastic', 'TextileTrash', 'Vegetation', 'Cardboard'
        ]
        self.model = None
        self.history = None
        
    def load_and_preprocess_dataset(self, data_dir):
        """Load and preprocess your 9-class dataset"""
        images = []
        labels = []
        class_counts = {class_name: 0 for class_name in self.class_names}
        
        print("Loading dataset...")
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(data_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"⚠️ Warning: Directory {class_dir} not found. Skipping...")
                continue
                
            image_files = [f for f in os.listdir(class_dir) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            print(f"📁 {class_name}: {len(image_files)} images")
            
            for img_file in image_files:
                img_path = os.path.join(class_dir, img_file)
                try:
                    # Read and preprocess image
                    img = cv2.imread(img_path)
                    if img is None:
                        continue
                        
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (self.img_width, self.img_height))
                    img = img.astype('float32') / 255.0
                    
                    images.append(img)
                    labels.append(class_idx)
                    class_counts[class_name] += 1
                    
                except Exception as e:
                    print(f"❌ Error loading {img_path}: {e}")
        
        print("\n📊 Dataset Summary:")
        for class_name, count in class_counts.items():
            print(f"   {class_name}: {count} images")
        
        total_images = len(images)
        print(f"\n🎯 Total images loaded: {total_images}")
        
        if total_images == 0:
            raise ValueError("❌ No images found! Please check your dataset directory structure.")
        
        return np.array(images), np.array(labels), class_counts
    
    def create_advanced_model(self):
        """Create an advanced CNN model with regularization"""
        model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(self.img_height, self.img_width, 3),
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),
            
            # Classifier
            layers.Flatten(),
            layers.Dense(512, activation='relu', 
                        kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu',
                        kernel_regularizer=regularizers.l2(0.001)),
            layers.Dropout(0.3),
            layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        # Use fixed learning rate instead of scheduler to avoid the error
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_with_augmentation(self, data_dir, epochs=50, batch_size=32):
        """Train model with data augmentation - FIXED VERSION"""
        # Load dataset
        X, y, class_counts = self.load_and_preprocess_dataset(data_dir)
        
        # Split dataset
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n🎯 Training samples: {len(X_train)}")
        print(f"🎯 Validation samples: {len(X_val)}")
        
        # Create model
        self.model = self.create_advanced_model()
        print("\n📋 Model Architecture:")
        self.model.summary()
        
        # Callbacks - FIXED: Removed learning rate scheduler from callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                patience=10, 
                restore_best_weights=True,
                monitor='val_accuracy',
                min_delta=0.001
            ),
            keras.callbacks.ReduceLROnPlateau(
                factor=0.5, 
                patience=5, 
                min_lr=1e-7,
                monitor='val_loss',
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                'trained_model/best_waste_model.h5',
                save_best_only=True,
                monitor='val_accuracy',
                mode='max',
                verbose=1
            ),
            keras.callbacks.CSVLogger('trained_model/training_log.csv')
        ]
        
        # Data augmentation
        datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            shear_range=0.2,
            fill_mode='nearest'
        )
        
        # Train model - FIXED: Using proper data flow
        print("\n🚀 Starting training with data augmentation...")
        
        # Fit the data generator on training data
        datagen.fit(X_train)
        
        # Calculate steps per epoch
        steps_per_epoch = len(X_train) // batch_size
        
        self.history = self.model.fit(
            datagen.flow(X_train, y_train, batch_size=batch_size),
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        # Save final model
        self.model.save('trained_model/final_waste_model.h5')
        print("💾 Model saved to trained_model/final_waste_model.h5")
        
        # Generate comprehensive reports
        self.generate_training_reports(X_val, y_val, class_counts)
        
        return self.history
    
    def train_simple(self, data_dir, epochs=50, batch_size=32):
        """Simplified training without data augmentation for debugging"""
        # Load dataset
        X, y, class_counts = self.load_and_preprocess_dataset(data_dir)
        
        # Split dataset
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n🎯 Training samples: {len(X_train)}")
        print(f"🎯 Validation samples: {len(X_val)}")
        
        # Create simpler model for faster training
        self.model = self.create_simple_model()
        print("\n📋 Simple Model Architecture:")
        self.model.summary()
        
        # Simple callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(
                'trained_model/best_waste_model.h5',
                save_best_only=True,
                monitor='val_accuracy'
            )
        ]
        
        print("\n🚀 Starting simple training...")
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        # Save final model
        self.model.save('trained_model/final_waste_model.h5')
        print("💾 Model saved to trained_model/final_waste_model.h5")
        
        # Generate reports
        self.generate_training_reports(X_val, y_val, class_counts)
        
        return self.history
    
    def create_simple_model(self):
        """Create a simpler model for faster training"""
        model = keras.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(self.img_height, self.img_width, 3)),
            layers.MaxPooling2D(2, 2),
            
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D(2, 2),
            
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D(2, 2),
            
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def generate_training_reports(self, X_val, y_val, class_counts):
        """Generate training reports and visualizations"""
        # Predictions for validation set
        y_pred = self.model.predict(X_val)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # 1. Classification Report
        print("\n📈 Classification Report:")
        print(classification_report(y_val, y_pred_classes, 
                                  target_names=self.class_names))
        
        # 2. Confusion Matrix
        plt.figure(figsize=(12, 10))
        cm = confusion_matrix(y_val, y_pred_classes)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names, 
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('trained_model/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Training History
        self.plot_training_history()
        
        # 4. Class Distribution
        self.plot_class_distribution(class_counts)
        
        # 5. Calculate final accuracy
        val_accuracy = np.mean(y_pred_classes == y_val)
        print(f"\n🎯 Final Validation Accuracy: {val_accuracy:.2%}")
    
    def plot_training_history(self):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('trained_model/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_class_distribution(self, class_counts):
        """Plot class distribution"""
        plt.figure(figsize=(12, 6))
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        
        bars = plt.bar(classes, counts, color='skyblue', edgecolor='black')
        plt.title('Class Distribution in Dataset')
        plt.xlabel('Waste Categories')
        plt.ylabel('Number of Images')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{count}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('trained_model/class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    # Create directories
    os.makedirs('trained_model', exist_ok=True)
    
    print("🚀 Smart Waste Classification - 9 Categories")
    print("=" * 50)
    print("📁 Classes: FoodOrganics, Glass, Metal, MiscellaneousTrash,")
    print("            Paper, Plastic, TextileTrash, Vegetation, Cardboard")
    print("=" * 50)
    
    # Initialize classifier
    classifier = AdvancedWasteClassifier()
    
    # Ask user which training mode to use
    print("\n🎮 Training Options:")
    print("1. Advanced Training (with data augmentation) - Recommended")
    print("2. Simple Training (faster, good for testing)")
    
    choice = input("Choose training mode (1 or 2): ").strip()
    
    data_directory = "dataset"
    
    if choice == "2":
        print("\n🚀 Starting SIMPLE training...")
        classifier.train_simple(data_directory, epochs=30)
    else:
        print("\n🚀 Starting ADVANCED training with data augmentation...")
        classifier.train_with_augmentation(data_directory, epochs=50)

if __name__ == "__main__":
    main()