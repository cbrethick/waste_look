import os
import cv2

def verify_dataset_structure():
    """Verify your dataset has the correct 9-class structure"""
    expected_classes = [
        'FoodOrganics', 'Glass', 'Metal', 'MiscellaneousTrash',
        'Paper', 'Plastic', 'TextileTrash', 'Vegetation', 'Cardboard'
    ]
    
    dataset_path = "dataset"
    
    if not os.path.exists(dataset_path):
        print("❌ Dataset folder not found!")
        return False
    
    print("🔍 Verifying dataset structure...")
    print("Expected classes:", expected_classes)
    print()
    
    all_good = True
    total_images = 0
    
    for class_name in expected_classes:
        class_path = os.path.join(dataset_path, class_name)
        
        if not os.path.exists(class_path):
            print(f"❌ Missing class folder: {class_name}")
            all_good = False
            continue
        
        # Count images in class
        image_files = [f for f in os.listdir(class_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"✅ {class_name}: {len(image_files)} images")
        total_images += len(image_files)
        
        # Check first image can be loaded
        if image_files:
            try:
                img_path = os.path.join(class_path, image_files[0])
                img = cv2.imread(img_path)
                if img is None:
                    print(f"⚠️  Warning: Could not read image in {class_name}")
            except:
                print(f"⚠️  Warning: Error reading image in {class_name}")
    
    print(f"\n📊 Total images: {total_images}")
    
    if all_good:
        print("🎉 Dataset structure is correct! You can start training.")
    else:
        print("❌ Please fix the dataset structure issues above.")
    
    return all_good

if __name__ == "__main__":
    verify_dataset_structure()