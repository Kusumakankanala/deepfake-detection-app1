# Deepfake Video Detection - End-to-End AI Application

## Overview
A fully deployed deep learning web application that detects AI-generated deepfake videos in real time using an ensemble of 5 state-of-the-art neural network architectures with transfer learning and sequential modeling.

## Live Application
- Flask web app where users upload videos
- Real-time REAL vs FAKE prediction
- Powered by trained EfficientNetB2 and InceptionV3 models

## Models Built and Trained
| Model | Architecture | Features |
|-------|-------------|---------|
| InceptionV3 + GRU | Spatial + temporal analysis | 2048 features |
| EfficientNetB2 + GRU | High-efficiency feature extraction | 1408 features |
| ResNet50 + GRU + LSTM | Deep ensemble detection | 2048 features |
| MobileNetV2 + RNN | Lightweight real-time detection | Fast inference |
| VGG + Sequence | Baseline architecture | Comparison |

## Tech Stack
- **Deep Learning:** Python, TensorFlow, Keras
- **Web Deployment:** Flask
- **Computer Vision:** OpenCV, dlib
- **Sequence Modeling:** GRU, LSTM, RNN
- **Transfer Learning:** ImageNet pretrained models
- **Frontend:** HTML, CSS

## Project Structure
```
deepfake-detection-app/
├── notebooks/
│   ├── Pre-Processing.ipynb        # Data pipeline and frame extraction
│   ├── InceptionV3_Model.ipynb     # InceptionV3 + GRU model
│   ├── EfficientNetB2.ipynb        # EfficientNetB2 + GRU model
│   ├── ResNet50_CNN_GRU.ipynb      # ResNet50 + GRU + LSTM model
│   ├── MobileNetv2_RNN.ipynb       # MobileNetV2 + RNN model
│   └── VGG.ipynb                   # VGG baseline model
├── deployment/
│   ├── app.py                      # Flask application
│   ├── main.py                     # Main application logic
│   ├── requirements.txt            # Dependencies
│   └── templates/
│       └── upload.html             # Web interface
├── metadata.json                   # Dataset labels and mappings
└── README.md
```

## Pipeline
1. User uploads video through web interface
2. Frame extraction using OpenCV
3. Face detection using dlib
4. Feature extraction via pretrained CNN model
5. Temporal sequence analysis via GRU/LSTM layers
6. Real-time REAL vs FAKE classification output

## Dataset
- REAL and FAKE labeled video categories
- Metadata JSON with original and fake video mappings
- Preprocessed frame sequences for model training and validation
- Train/validation split with GPU-accelerated training on Google Colab

## Key Technical Details
- Transfer learning from ImageNet pretrained CNN models
- GRU/LSTM layers for video frame sequence temporal modeling
- Adam optimizer with categorical crossentropy loss function
- Dropout regularization (0.4) to prevent overfitting
- 100 epochs training with model checkpointing
- GPU accelerated training on Google Colab

## Research Publication
Published academic research paper on deepfake detection methodology.
**Institution:** QIS College of Engineering and Technology, Department of Computer Science and Business Systems, 2024
**Co-authors:** N. Yaswanth, K. Kusuma, V. Pujitha, K. Mohan Kumar, M. Khader Bhasha
