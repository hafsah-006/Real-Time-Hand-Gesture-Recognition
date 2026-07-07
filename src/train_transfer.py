import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import os

# --- 1. Configuration ---
DATA_PATH = 'dataset_cleaned'
IMG_SIZE = (224, 224) # MobileNetV2 standard input size
BATCH_SIZE = 16
EPOCHS = 10 # We need far fewer epochs because the model is already smart!

print("Setting up data augmentation...")

# --- 2. Data Augmentation ---
# --- 2. Data Augmentation ---
datagen = ImageDataGenerator(
    rescale=1./255,          
    rotation_range=30,       # Increased rotation
    width_shift_range=0.2,   
    height_shift_range=0.2,  
    zoom_range=0.2,          
    brightness_range=[0.4, 1.5], # NEW: Simulates shadows and bright lights
    horizontal_flip=True,        # NEW: Teaches the model both Left and Right hands
    validation_split=0.2     
)

train_generator = datagen.flow_from_directory(
    DATA_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    DATA_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    subset='validation'
)

# --- 3. Load the Pre-Trained Benchmark Model ---
print("\nDownloading MobileNetV2 Base...")
# include_top=False means we chop off the original 1000-class output layer
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')

# THE MOST IMPORTANT LINE: Freeze the base model so we don't destroy its existing knowledge
base_model.trainable = False 

# --- 4. Build Our Custom Head ---
print("Attaching custom output layers...")
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(), # Compresses the complex 2D features into a 1D vector
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3), # Reduced dropout since the base model is highly stable
    layers.Dense(5, activation='softmax') # Our 5 gesture classes
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# --- 5. Train and Save ---
print("\nStarting Transfer Learning...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator
)

os.makedirs('models', exist_ok=True)
model.save('models/gesture_mobilenet_model.keras')
print("\nModel saved successfully to models/gesture_mobilenet_model.keras!")
print("Class mapping:", train_generator.class_indices)