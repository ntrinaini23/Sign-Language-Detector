import os
import cv2
import numpy as np
from engine.hand_tracker import HandTracker

def process_and_extract_landmarks(dataset_dir="dataset", output_dir="models"):
    """
    Scans dataset_dir for sign language folders, reads images, extracts 63 normalized hand 
    landmark features using MediaPipe, and saves them for neural network training.
    """
    print("[*] Starting hand landmark extraction service...")
    tracker = HandTracker(mode=True)  # Use static_image_mode = True for single images
    
    X = []
    y = []
    class_names = []
    
    if not os.path.exists(dataset_dir):
        print(f"[!] Target directory '{dataset_dir}' does not exist!")
        print("[!] Please download your Kaggle dataset first using the instructions in README.md.")
        return

    # Gather directory folders
    folders = [f for f in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, f))]
    folders.sort()
    
    if not folders:
        print(f"[!] No folders found inside '{dataset_dir}'.")
        return

    print(f"[*] Found {len(folders)} classes in dataset folder.")
    
    for folder in folders:
        # Determine class label (e.g. "A-samples" -> "A", or "A" -> "A")
        label = folder
        if folder.endswith("-samples"):
            label = folder.replace("-samples", "")
            
        class_names.append(label)
        folder_path = os.path.join(dataset_dir, folder)
        
        # Read files
        images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        print(f"[*] Extracting class '{label}' from '{folder}' ({len(images)} images)...")
        
        success_count = 0
        for idx, img_name in enumerate(images):
            img_path = os.path.join(folder_path, img_name)
            
            # Read file using cv2
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            # Perform hand landmarks extraction and normalization (relative to wrist)
            # Find hands process must run first
            tracker.find_hands(img, draw=False)
            features = tracker.get_normalized_features(img)
            
            if features is not None:
                X.append(features)
                y.append(label)
                success_count += 1
                
        print(f"   [+] Hand detected in {success_count}/{len(images)} images for class '{label}'.")

    # Save to disk
    os.makedirs(output_dir, exist_ok=True)
    
    if len(X) > 0:
        X_array = np.array(X, dtype=np.float32)
        y_array = np.array(y)
        classes_array = np.array(sorted(list(set(class_names))))
        
        np.save(os.path.join(output_dir, "X_landmarks.npy"), X_array)
        np.save(os.path.join(output_dir, "y_labels.npy"), y_array)
        np.save(os.path.join(output_dir, "class_names.npy"), classes_array)
        
        print("\n[+] Landmark extraction completed successfully!")
        print(f"    - Total Samples Collected: {len(X_array)}")
        print(f"    - Features Dimension: {X_array.shape}")
        print(f"    - Saved Landmark Matrix: {os.path.join(output_dir, 'X_landmarks.npy')}")
        print(f"    - Saved Labels Array: {os.path.join(output_dir, 'y_labels.npy')}")
        print(f"    - Class Labels Saved: {os.path.join(output_dir, 'class_names.npy')} -> {list(classes_array)}")
    else:
        print("[!] Extraction failed. No hand landmarks detected in any images.")

if __name__ == "__main__":
    process_and_extract_landmarks()
