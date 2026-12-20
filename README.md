# Drowsiness Detection Techniques

A real-time driver drowsiness detection project implementing two computer vision and machine learning approaches to identify signs of driver fatigue using a webcam.

## Project Overview

This project explores two different techniques for detecting driver drowsiness:

### 1. CNN-Based Drowsiness Detection

- Uses a Convolutional Neural Network (CNN) trained on eye images.
- Detects eye states using Haar Cascade classifiers.
- Processes eye regions and predicts their state using a trained deep learning model.
- Applies prediction smoothing across multiple frames.
- Generates an alert when drowsiness is detected.

**Model architecture:**
- Input: 128 × 128 × 3
- Three convolutional layers (32, 64, 128 filters)
- Max pooling layers
- Flatten layer
- Sigmoid output layer

Trained model: `models/drowsiness_model.h5`

### 2. MediaPipe-Based Drowsiness Detection

- Uses MediaPipe Face Mesh for facial landmark detection.
- Extracts eye landmarks.
- Calculates the Eye Aspect Ratio (EAR).
- Tracks consecutive frames with low EAR values.
- Triggers an alert when prolonged eye closure is detected.

## Repository Structure

```text
Drowsiness-detection-techniques/
│
├── src/
│   ├── DROWSINESS_DETECTION_CNN.py
│   └── DROWSINESS_DETECTOR_MEDIAPIPE.py
│
├── models/
│   └── drowsiness_model.h5
│
├── docs/
│   └── Drowsiness_Detection_Student_Thesis.pdf
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/anirudhbalaji18/Drowsiness-detection-techniques.git

cd Drowsiness-detection-techniques
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

### CNN-Based Detection

```bash
python src/DROWSINESS_DETECTION_CNN.py
```

### MediaPipe-Based Detection

```bash
python src/DROWSINESS_DETECTOR_MEDIAPIPE.py
```

Ensure that a working webcam is connected.

## Technologies Used

- Python
- OpenCV
- NumPy
- TensorFlow / Keras
- MediaPipe
- Haar Cascade Classifiers
- Convolutional Neural Networks
- Eye Aspect Ratio (EAR)

## Documentation

The detailed project thesis is available in the `docs/` directory.

## Author

**Anirudh Balaji**

GitHub: [anirudhbalaji18](https://github.com/anirudhbalaji18)

---

*This project is intended for educational and research purposes. It is not a certified automotive safety system.*
