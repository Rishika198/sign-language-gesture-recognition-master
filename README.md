# Sign Language Gesture Recognition Using CNN and LSTM

A deep learning project for recognizing sign language gestures from video sequences. The system combines **InceptionV3 (CNN)** for extracting spatial features from video frames with an **LSTM (RNN)** for learning the temporal movement patterns of gestures.

The project supports video-based gesture prediction, webcam-based recognition, hand segmentation, and speech feedback. It also includes a Streamlit dashboard for demonstrations, model evaluation, and training.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Training and Evaluation](#training-and-evaluation)
- [Current Results](#current-results)
- [Notes and Limitations](#notes-and-limitations)
- [License](#license)

## Overview

Sign language is an important means of communication for people with hearing or speech impairments. This project explores automatic recognition of sign language gestures from video sequences using deep learning.

A video contains both visual information (hand shape and appearance) and temporal information (how the hands move over time). To learn both, the project uses a two-stage architecture:

1. **Spatial feature extraction:** InceptionV3 processes sampled video frames and produces a 2048-dimensional feature vector for each frame.
2. **Temporal sequence classification:** An LSTM learns from the ordered frame features and predicts the corresponding gesture class.

The implementation uses the **Argentinian Sign Language (LSA64)** dataset. The included configuration uses four gesture classes by default: `Accept`, `Appear`, `Argentina`, and `Away`. The data-preparation script can be configured for other classes supported by its LSA64 label mapping.

## Features

- **Video gesture recognition:** Upload an MP4 video and classify the gesture sequence.
- **Live webcam recognition:** Capture gesture sequences through a webcam using OpenCV.
- **Hand segmentation:** Isolate hand regions using either a skin-tone mode or a color-glove mode.
- **Voice feedback:** Speak the recognized gesture using Windows speech support in the desktop camera application or browser text-to-speech in the web dashboard.
- **Streamlit dashboard:** Use a browser-based interface for camera input, video demonstrations, prediction probabilities, and results.
- **Training pipeline:** Prepare data, extract frames, generate CNN features, train the LSTM, and evaluate the model.
- **Prediction confidence:** Display the predicted class and its confidence/probability distribution.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | CNN feature extraction and LSTM implementation/training |
| Torchvision | InceptionV3 model and image transformations |
| OpenCV | Video capture, frame processing, and hand segmentation |
| NumPy | Numerical operations and feature arrays |
| Pandas | Displaying prediction and evaluation data |
| Streamlit | Interactive web dashboard |
| Pillow (PIL) | Image loading and processing |
| scikit-learn | Dataset splitting and evaluation metrics |
| tqdm | Progress indicators during data processing |

## Model Architecture

The recognition workflow is:

```text
Input Gesture Video / Webcam
            |
            v
     Frame Sampling
       (30 frames)
            |
            v
      Hand Segmentation
       (OpenCV)
            |
            v
       InceptionV3
          (CNN)
            |
            v
  2048-D Feature Vector
       per Frame
            |
            v
       LSTM Network
          (RNN)
            |
            v
    Fully Connected Layer
            |
            v
    Predicted Gesture Class
            |
            v
  Display Result + Voice Feedback
```

### 1. Frame Sampling and Hand Segmentation

The video-processing module samples a fixed number of frames from each video. The default pipeline uses 30 frames per video. If a video contains fewer frames, the final frame is repeated to reach the required sequence length.

OpenCV is used to process frames and isolate the hand region. The segmentation module provides:
- **Skin mode:** HSV-based skin-tone segmentation for webcam input.
- **Glove mode:** Color-boundary segmentation designed for the colored gloves used in the LSA64 dataset.

### 2. Spatial Feature Extraction — InceptionV3

Each processed frame is resized to 299 × 299 pixels and passed through an InceptionV3 model with pretrained ImageNet weights. The final fully connected classification layer is replaced with an identity layer to obtain a **2048-dimensional feature representation**.

These frame-level representations are saved in pickle files and used as input to the sequence model.

### 3. Temporal Classification — LSTM

The sequence of frame features is passed to a PyTorch LSTM network. The implementation uses:
- Input feature size: 2048
- Hidden size: 256
- LSTM layers: 1
- Dropout: 0.2
- Output size: Number of gesture classes

The output from the final time step is passed through a fully connected layer to produce class scores. Softmax is used during prediction to obtain class probabilities.

## Dataset

This project uses the **LSA64 (Argentinian Sign Language Gestures)** dataset.

- Dataset information: [LSA64 — Argentinian Sign Language Gestures](https://facundoq.github.io/datasets/lsa64/)
- The dataset contains 64 gesture categories.
- The included data-preparation script maps LSA64 class IDs to gesture names.
- The default pipeline configuration selects four classes: `Accept`, `Appear`, `Argentina`, and `Away`.
- Default split: 8 training videos and 2 test videos per selected class.

**Important:** The dataset archive (`lsa64_cut.zip`) is not included in this project ZIP. Obtain the dataset separately and review its terms of use. The original project documentation states that the dataset is provided for academic purposes; follow the dataset owners' conditions and cite the dataset paper where required.

## Project Structure

The uploaded archive contains a root-level set of convenience launchers and the main implementation in the nested `sign-language-gesture-recognition-master/` directory.

```text
sign-language-gesture-recognition-master-main/
│
├── README.md
├── README_RUN.md
├── app.py                  # Root launcher for the Streamlit app
├── live_camera.py          # Root launcher for desktop camera app
├── run.py                  # Main command-line entry point
│
└── sign-language-gesture-recognition-master/
    ├── app.py              # Streamlit dashboard
    ├── live_camera.py      # Live webcam recognition and voice feedback
    ├── run.py              # Project command-line entry point
    ├── pipeline.py         # End-to-end training and evaluation pipeline
    ├── prepare_data.py     # Extracts and splits dataset videos
    ├── video_to_frame.py   # Samples video frames and segments hands
    ├── handsegment.py      # Hand segmentation methods
    ├── extract_features.py # InceptionV3 feature extraction
    ├── predict_spatial.py  # Spatial prediction/feature utility
    ├── rnn_model.py        # LSTM model definition
    ├── rnn_train.py        # LSTM training
    ├── rnn_eval.py         # Model evaluation
    ├── rnn_utils.py        # Data loading and label utilities
    ├── retrained_labels.txt
    ├── result.txt          # Included prediction log
    ├── predicted-frames-GlobalPool-train.pkl
    ├── predicted-frames-GlobalPool-test.pkl
    ├── Final Report.pdf
    └── LICENSE
```

Generated folders and files such as `train_videos/`, `test_videos/`, `train_frames/`, `test_frames/`, and `checkpoints/` are created or used during the pipeline. They may not all be present in a fresh copy of the project.

## Installation

### Prerequisites

- Python 3.9 or a compatible Python version supported by your installed PyTorch and Torchvision releases.
- A webcam for live camera recognition.
- The LSA64 dataset archive if you want to run the complete training pipeline.
- Internet access the first time the pretrained InceptionV3 weights need to be downloaded.

### 1. Clone or Extract the Repository

Extract the downloaded ZIP file, then open a terminal in the outer project folder:

```bash
cd sign-language-gesture-recognition-master-main
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**macOS / Linux**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

The supplied archive does not include a `requirements.txt` file. Install the main packages with:

```bash
pip install torch torchvision opencv-python numpy pandas streamlit pillow scikit-learn tqdm
```

For desktop voice output on Windows, the camera script attempts to use Windows SAPI through `pywin32`, with a PowerShell fallback. If needed, install:

```bash
pip install pywin32
```

Depending on your operating system and installed PyTorch version, you may need to select a compatible PyTorch/Torchvision installation from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Running the Project

Run commands below from the **outer project folder** unless stated otherwise.

### Option 1: Launch the Desktop Live Camera

```bash
python run.py camera
```

Alternatively:

```bash
python live_camera.py
```

The live camera application uses the trained checkpoint at:

```text
sign-language-gesture-recognition-master/checkpoints/pool.pth
```

The checkpoint is generated by training; it is not included in the uploaded ZIP. Train the model first if this file is not available.

**Camera controls**

| Key | Action |
|---|---|
| `SPACE` | Record a gesture sequence (30 frames) and predict the sign |
| `C` | Toggle continuous recognition mode |
| `M` | Toggle between skin and glove segmentation |
| `Q` or `ESC` | Exit the camera window |

### Option 2: Launch the Streamlit Web Dashboard

```bash
streamlit run app.py
```

You can also use:

```bash
python run.py app
```

The dashboard contains four main sections:

1. **Live Camera & Voice:** Launch the desktop camera or capture a browser webcam image for a prediction.
2. **Video File Demo:** Select an extracted test video or upload an MP4, then view the segmentation and prediction results.
3. **Performance & Results:** View the available prediction log and calculate the accuracy represented by that log.
4. **Train & Pipeline:** Select gesture classes and training settings, then run the complete pipeline.

The web dashboard also requires the trained checkpoint for model predictions. Its training tab expects the dataset archive to be available as `lsa64_cut.zip` in the main implementation directory when running the pipeline.

### Option 3: Run the Complete Training Pipeline

Place `lsa64_cut.zip` in the main implementation directory:

```text
sign-language-gesture-recognition-master/
```

From that directory, run:

```bash
python pipeline.py
```

Or, from the outer project folder:

```bash
python run.py pipeline
```

The default pipeline performs these steps:

1. Extract selected LSA64 videos into training and test folders.
2. Sample video frames and apply hand segmentation.
3. Extract InceptionV3 features for the training and test frames.
4. Train the LSTM model and save its checkpoint.
5. Evaluate the trained model and write predictions to `result.txt`.

The default settings use four classes, 8 training videos and 2 test videos per class, 30 frames per video, 25 training epochs, and a batch size of 16.

You can customize the pipeline from the command line:

```bash
python pipeline.py --zip_path lsa64_cut.zip --classes Accept Appear Argentina Away --train_count 8 --test_count 2 --frames 30 --epochs 25 --batch_size 16
```

## Training and Evaluation

The pipeline can be run end to end using the command above. The main stages can also be run individually from the nested implementation directory.

### Train the LSTM

```bash
python rnn_train.py predicted-frames-GlobalPool-train.pkl pool.pth --epochs 25 --batch_size 16
```

The trained checkpoint is saved inside the `checkpoints/` directory.

### Evaluate the Model

```bash
python rnn_eval.py predicted-frames-GlobalPool-test.pkl pool.pth
```

The evaluation script prints the test accuracy and classification report, and writes the ground-truth and predicted labels to `result.txt`.

## Current Results

The ZIP includes a `result.txt` prediction log containing **8 test predictions** across the four default gesture classes:

| Gesture | Correct predictions in included log |
|---|---:|
| Accept | 2 / 2 |
| Appear | 2 / 2 |
| Argentina | 2 / 2 |
| Away | 2 / 2 |
| **Total** | **8 / 8** |

This included log corresponds to **100% accuracy on those 8 recorded examples**. It is a very small test sample and should not be interpreted as evidence of 100% accuracy on the full LSA64 dataset or on unseen real-world users and environments. For a reliable performance estimate, run evaluation on a larger, representative test set.

## Notes and Limitations

- The supplied ZIP does not include the original `lsa64_cut.zip` dataset archive or a trained `checkpoints/pool.pth` checkpoint. These are needed to reproduce training and run the model-based camera/video predictions.
- The project includes precomputed feature pickle files and a prediction log, but the log alone does not establish general model performance.
- Webcam recognition quality can depend on lighting, camera quality, background, hand position, and segmentation mode.
- The included browser webcam snapshot path repeats a single captured frame to form a sequence. For dynamic gestures, a video sequence provides temporal information that a single still image cannot capture.
- The default camera speech implementation uses Windows speech support. Browser speech feedback depends on browser support for the Web Speech API.
- The default configuration is set up for four LSA64 classes. To use other classes, configure the class selection and ensure the corresponding training data and labels are prepared.

## License

The nested project includes an MIT License file. Review the included `LICENSE` file for its terms and preserve the original copyright and license notice when redistributing applicable project code.

The LSA64 dataset has separate usage conditions. Its terms are not replaced by the software license; consult the dataset owners' documentation before using or redistributing the data.

---

**Project:** Sign Language Gesture Recognition Using CNN and LSTM  
**Dataset:** Argentinian Sign Language Gestures (LSA64)
