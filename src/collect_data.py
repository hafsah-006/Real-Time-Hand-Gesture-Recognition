import cv2
import os
import time

# --- Configuration ---
ACTIONS = ['peace', 'fist', 'palm_open', 'thumbs_up', 'point']
DATA_PATH = 'dataset' # Points to the folder you created
NUM_IMAGES_PER_CLASS = 100
DELAY_BETWEEN_CLASSES = 5  # Seconds to prepare before next gesture

# Initialize webcam
cap = cv2.VideoCapture(0)

print("Starting Data Collection Pipeline...")

for action in ACTIONS:
    # Create a subfolder for each gesture if it doesn't exist
    os.makedirs(os.path.join(DATA_PATH, action), exist_ok=True)
    
    print(f"\n---> PREPARE YOUR HAND FOR: {action.upper()}")
    print(f"---> Capturing starts in {DELAY_BETWEEN_CLASSES} seconds...")
    time.sleep(DELAY_BETWEEN_CLASSES)
    
    img_counter = 0
    while img_counter < NUM_IMAGES_PER_CLASS:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            continue
            
        # Flip frame horizontally so it acts like a mirror
        frame = cv2.flip(frame, 1)
        
        # Display overlay text on the webcam feed
        cv2.putText(frame, f'Collecting: {action}', (15, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f'Image {img_counter + 1}/{NUM_IMAGES_PER_CLASS}', (15, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
        
        cv2.imshow('Data Collection Window', frame)
        
        # Save the raw image to the corresponding folder
        img_path = os.path.join(DATA_PATH, action, f"{action}_{img_counter}.jpg")
        cv2.imwrite(img_path, frame)
        img_counter += 1
        
        # Add a 50ms delay between frames so you can slightly move your hand
        # Press 'q' if you need to emergency quit
        if cv2.waitKey(50) & 0xFF == ord('q'):
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("\nData collection complete! Check your 'dataset' folder.")