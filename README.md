# Real-Time Hand Gesture Recognition

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.11-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-red.svg)

## 📌 Project Overview
Engineered a real-time computer vision pipeline utilizing **MobileNetV2 (Transfer Learning)** to classify live hand gestures with **95% validation accuracy**. The system optimizes inference performance through automated spatial preprocessing (MediaPipe/OpenCV) and aggressive data augmentation to mitigate environmental variance and overfitting.

### Supported Gestures (5 Classes)
1. ✊ Fist
2. 🖐️ Palm Open
3. ✌️ Peace
4. ☝️ Point
5. 👍 Thumbs Up

---

## 🏗️ System Architecture & Pipeline

1. **Automated Preprocessing (`preprocess_data.py`)**: 
   - Utilizes **MediaPipe** to detect hand landmarks in raw datasets.
   - Extracts a dynamic spatial bounding box (with custom padding) around the hand.
   - Crops out environmental background noise and resizes images to `224x224` to match MobileNetV2's required input tensor.
2. **Transfer Learning Model (`train_transfer.py`)**: 
   - Freezes the base weights of **MobileNetV2** (pre-trained on ImageNet).
   - Attaches a custom dense classification head with Dropout layers for regularization.
   - Applies aggressive data augmentation (brightness shifting, rotation, horizontal flipping) to force the model to generalize beyond local lighting conditions.
3. **Real-Time Inference (`inference.py`)**: 
   - Captures low-latency live webcam feeds via **OpenCV**.
   - Normalizes and reshapes the live Region of Interest (ROI) and feeds it to the trained model.
   - Renders prediction labels and confidence scores directly onto the live video feed.

---

## ⚙️ Installation & Setup

Due to strict dependency alignments between TensorFlow, MediaPipe, and Protobuf, it is highly recommended to use **Python 3.11** and the exact versions listed below.

**1. Clone the repository & create a virtual environment:**
```bash
git clone [https://github.com/yourusername/gesture-recognition.git](https://github.com/yourusername/gesture-recognition.git)
cd gesture-recognition
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate