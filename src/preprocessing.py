import cv2
import mediapipe as mp
import os
import numpy as np

# --- 1. Configuration ---
INPUT_DIR = 'dataset'
OUTPUT_DIR = 'dataset_cleaned'
TARGET_SIZE = (224, 224) # MobileNetV2 benchmark size
PADDING = 100 # Extra pixels around the hand so we don't cut off fingertips

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

print("Starting benchmark preprocessing...")

# Create the output master directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 2. Processing Loop ---
processed_count = 0
skipped_count = 0

for action in os.listdir(INPUT_DIR):
    action_path = os.path.join(INPUT_DIR, action)
    if not os.path.isdir(action_path): continue
        
    # Create the corresponding subfolder in the cleaned directory
    os.makedirs(os.path.join(OUTPUT_DIR, action), exist_ok=True)
    
    print(f"Cleaning images for: {action}...")
    
    for img_name in os.listdir(action_path):
        img_path = os.path.join(action_path, img_name)
        img = cv2.imread(img_path)
        
        if img is None: continue
            
        h, w, _ = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        # If MediaPipe finds a hand, crop around it
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Find the extreme outer points of the hand
                x_coords = [int(lm.x * w) for lm in hand_landmarks.landmark]
                y_coords = [int(lm.y * h) for lm in hand_landmarks.landmark]
                
                # Add padding, ensuring we don't go outside the image boundaries
                x_min = max(0, min(x_coords) - PADDING)
                y_min = max(0, min(y_coords) - PADDING)
                x_max = min(w, max(x_coords) + PADDING)
                y_max = min(h, max(y_coords) + PADDING)
                
                # Crop the image to the bounding box
                cropped_img = img[y_min:y_max, x_min:x_max]
                
                # Resize the cropped hand to exactly 224x224
                final_img = cv2.resize(cropped_img, TARGET_SIZE)
                
                # Save the cleaned image
                save_path = os.path.join(OUTPUT_DIR, action, img_name)
                cv2.imwrite(save_path, final_img)
                processed_count += 1
        else:
            # If no hand is found, we skip it to ensure our dataset is 100% clean
            skipped_count += 1

print(f"\nPreprocessing Complete!")
print(f"Successfully cleaned and cropped: {processed_count} images.")
print(f"Skipped (no clear hand detected): {skipped_count} images.")
print("Check your new 'dataset_cleaned' folder!")