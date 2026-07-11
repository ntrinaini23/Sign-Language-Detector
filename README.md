# 🤟 AI Sign Language Predictive Communicator

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-orange?logo=tensorflow)
![OpenCV](https://img.shields.io/badge/OpenCV-ComputerVision-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-HandTracking-red)
![Flask](https://img.shields.io/badge/Backend-Flask-black?logo=flask)
![React](https://img.shields.io/badge/Frontend-React-61DAFB?logo=react)
![License](https://img.shields.io/badge/License-MIT-success)

</p>

> **An AI-powered assistive communication system that recognizes sign language gestures in real time, predicts intended words using NLP, and converts them into speech.**

---

# 📖 Overview

Communication should never be a barrier.

This project combines **Computer Vision**, **Deep Learning**, and **Natural Language Processing** to build an intelligent sign language communication assistant.

Instead of simply recognizing hand signs, the system understands sequences of gestures, predicts the intended word using a Trie-based language model, constructs complete sentences, and converts them into natural speech.

The entire pipeline is optimized for real-time inference with a modular architecture suitable for research, learning, and accessibility applications.

---

# ✨ Features

- 🎥 Real-time hand gesture recognition
- ✋ MediaPipe hand landmark extraction
- 🧠 Deep Learning gesture classification
- 🔤 Trie-based predictive word suggestions
- 📝 Sentence construction engine
- 🔊 Text-to-Speech output
- 📷 OpenCV webcam integration
- ⚡ Prediction smoothing for stable recognition
- 📊 End-to-end ML training pipeline
- 🌐 Flask REST API
- ⚛️ React + Vite frontend

---

# 🏗️ System Architecture

```

Webcam
│
▼
MediaPipe Hand Tracking
│
▼
63 Landmark Feature Extraction
│
▼
TensorFlow Neural Network
│
▼
Gesture Prediction
│
▼
Prediction Smoothing
│
▼
Trie-Based Word Prediction
│
▼
Sentence Builder
│
▼
Text-to-Speech Engine

```

---

# 🛠 Tech Stack

## Artificial Intelligence

- TensorFlow / Keras
- MediaPipe
- OpenCV
- NumPy
- Scikit-learn

## Backend

- Flask
- REST APIs

## Frontend

- React
- Vite
- TypeScript

## NLP

- Trie Data Structure
- Predictive Text Engine

---

# 📂 Project Structure

```

├── app.py
├── extract_landmarks.py
├── train_landmark_model.py
├── engine/
│   ├── gesture_engine.py
│   ├── hand_tracker.py
│   └── smoothing.py
│
├── logic/
│   ├── predictor.py
│   ├── trie.py
│   └── dictionary.txt
│
├── utils/
│   ├── speech.py
│   └── kaggle_downloader.py
│
├── templates/
├── static/
├── src/
└── models/

```

---

# ⚙️ Workflow

### Step 1

Capture live webcam frames.

↓

### Step 2

Detect hand landmarks using MediaPipe.

↓

### Step 3

Extract normalized 63-dimensional feature vectors.

↓

### Step 4

Classify gestures using a trained TensorFlow model.

↓

### Step 5

Smooth predictions to reduce noisy outputs.

↓

### Step 6

Generate intelligent word suggestions with a Trie.

↓

### Step 7

Construct complete sentences.

↓

### Step 8

Convert text into speech.

---

# 🧠 Machine Learning Pipeline

### Dataset

Custom Sign Language Dataset

↓

### Landmark Extraction

MediaPipe Hands

↓

### Feature Engineering

63 Landmark Coordinates

↓

### Model

Multi-Layer Perceptron (MLP)

↓

### Training

TensorFlow / Keras

↓

### Deployment

Flask Inference API

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/yourusername/sign-language-predictive-communicator.git
```

Install Python dependencies

```bash
pip install -r requirements.txt
```

Install frontend dependencies

```bash
npm install
```

Run the Flask server

```bash
python app.py
```

Run the frontend

```bash
npm run dev
```

---

# 📸 Future Improvements

- Sentence-level Transformer models
- LSTM gesture sequence recognition
- Multilingual translation
- Mobile application
- Cloud deployment
- Personalized vocabulary learning
- Support for complete ASL alphabet
- Edge-device optimization

---

# 🌍 Applications

- Assistive communication
- Accessibility technology
- Healthcare
- Smart classrooms
- Human-computer interaction
- AI research
- Educational platforms

---

# 👨‍💻 Contributors

Developed as an AI-powered accessibility project integrating:

- Computer Vision
- Deep Learning
- Natural Language Processing
- Human-Centered AI

---

# ⭐ Support

If you found this project useful:

⭐ Star this repository

🍴 Fork it

🧠 Contribute improvements

📢 Share it with the community

---

## "Technology becomes truly intelligent when it helps people communicate without barriers."
