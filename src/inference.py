import cv2
import numpy as np
import tensorflow as tf

# 1. Load the CORRECT Transfer Learning model
model = tf.keras.models.load_model('models/gesture_mobilenet_model.keras')

# 2. Map the classes exactly as they printed out during training
ACTIONS = ['fist', 'palm_open', 'peace', 'point', 'thumbs_up'] 

cap = cv2.VideoCapture(0)
print("Starting live inference... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    
    # Region of Interest (ROI) box
    roi_top, roi_bottom, roi_right, roi_left = 100, 350, 100, 350
    cv2.rectangle(frame, (roi_left, roi_top), (roi_right, roi_bottom), (0, 255, 0), 2)
    
    roi = frame[roi_top:roi_bottom, roi_right:roi_left]
    
    if roi.shape[0] > 0 and roi.shape[1] > 0:
        # 3. Resize specifically to MobileNet's required 224x224
        roi_resized = cv2.resize(roi, (224, 224))
        roi_normalized = roi_resized / 255.0 
        roi_reshaped = np.expand_dims(roi_normalized, axis=0) 
        
        # Predict
        prediction = model.predict(roi_reshaped, verbose=0)
        class_id = np.argmax(prediction)
        confidence = np.max(prediction)
        
        if confidence > 0.70:
            gesture = ACTIONS[class_id]
            text = f'{gesture.upper()} ({confidence*100:.0f}%)'
            cv2.putText(frame, text, (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow('Gesture Recognition', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()