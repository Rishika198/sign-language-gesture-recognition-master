# Real-Time Sign Language Gesture Recognition from Video Sequences

<p align="center">
  <strong>Video-based sign language gesture recognition using InceptionV3 (CNN) and LSTM (RNN)</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.x-blue?logo=python">
  <img alt="PyTorch" src="https://img.shields.io/badge/Deep%20Learning-PyTorch-ee4c2c?logo=pytorch">
  <img alt="OpenCV" src="https://img.shields.io/badge/Computer%20Vision-OpenCV-5c3ee8?logo=opencv">
  <img alt="Streamlit" src="https://img.shields.io/badge/Interface-Streamlit-ff4b4b?logo=streamlit">
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-LSA64-green">
</p>

A computer-vision and deep-learning project that recognizes **isolated sign language gestures from video sequences**. It combines a Convolutional Neural Network (CNN) to learn visual information from individual frames with a Long Short-Term Memory (LSTM) network to learn how the gesture changes over time.

The repository contains a modern PyTorch implementation with a webcam application, a Streamlit dashboard, a training/evaluation pipeline, sample prediction outputs, and a project report documenting the original 46-class experiment.

> **Important when reading the results:** this repository contains two different result contexts. The accompanying 2017 project report documents a 46-class experiment with 95.217% accuracy on 460 test videos. The current runnable pipeline defaults to four classes and the included `result.txt` contains eight correct predictions. These are separate experiments and should not be combined or presented as the same evaluation.

---

## Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Key Features](#key-features)
- [How the System Works](#how-the-system-works)
- [Model Architecture](#model-architecture)
- [Dataset and Gesture Classes](#dataset-and-gesture-classes)
- [Results and Performance](#results-and-performance)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Run the Project](#run-the-project)
- [Train the Model](#train-the-model)
- [Evaluate the Model](#evaluate-the-model)
- [Application Controls](#application-controls)
- [Configuration](#configuration)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [References](#references)
- [License](#license)

## Project Overview

Sign language is a visual language in which hand gestures, movement, and other visual cues communicate meaning. Recognizing a gesture from a video is more challenging than classifying a single image because a video contains two kinds of information:

- **Spatial information:** hand shape, position, and visual appearance in each frame.
- **Temporal information:** the order and movement of the hands across successive frames.

This project addresses both types of information through a two-stage deep-learning architecture:

1. **InceptionV3 CNN** extracts a visual feature vector from each sampled video frame.
2. **LSTM RNN** processes the ordered feature vectors as a sequence and predicts the gesture category.

The project is designed for isolated gesture classification using the Argentinian Sign Language dataset. It also provides camera-based and browser-based interfaces to demonstrate predictions.

## Objectives

- Build a vision-based system that recognizes gestures from video rather than relying on wearable sensors.
- Extract meaningful hand and frame information using image processing.
- Learn spatial features with a pretrained InceptionV3 network.
- Learn temporal relationships between frames with an LSTM network.
- Support offline video prediction and webcam-based interaction.
- Display predicted gesture labels and confidence scores.
- Provide spoken feedback for recognized gestures.

## Key Features

| Feature | Description |
|---|---|
| Video gesture recognition | Processes an uploaded or available video and predicts its gesture class. |
| Live webcam recognition | Captures a sequence of frames from a connected camera for prediction. |
| Hand segmentation | Includes skin-tone and colored-glove segmentation modes. |
| CNN feature extraction | Uses InceptionV3 to produce 2048-dimensional frame representations. |
| LSTM sequence classification | Learns temporal patterns from the ordered frame representations. |
| Prediction probabilities | Displays the model's class scores/probabilities in the web interface. |
| Voice feedback | Speaks the predicted gesture using desktop or browser speech support. |
| Streamlit dashboard | Provides camera, video-demo, results, and pipeline sections. |
| End-to-end training pipeline | Automates data preparation, frame extraction, feature extraction, training, and evaluation. |

## How the System Works

The overall workflow is:

```text
              Input Video / Webcam
                       |
                       v
               Video Frame Sampling
                  (30 frames)
                       |
                       v
                Hand Segmentation
                    (OpenCV)
                       |
                       v
               Frame Preprocessing
                 (299 x 299)
                       |
                       v
                InceptionV3 CNN
              Spatial Feature Encoder
                       |
                       v
          2048-D Feature Vector per Frame
                       |
                       v
                Ordered Sequence
                       |
                       v
                  LSTM Network
              Temporal Feature Learning
                       |
                       v
             Fully Connected Layer
                       |
                       v
              Predicted Gesture Class
                       |
             +---------+---------+
             |                   |
             v                   v
        Display Result       Voice Feedback
```

### Processing stages

**1. Video acquisition**

The system receives a video file or reads frames from a webcam. The current preprocessing pipeline samples a fixed number of frames from each video. The default is 30 frames.

**2. Frame sampling**

Frames are selected at approximately regular intervals across the video. If a video has fewer frames than the configured sequence length, the final frame is repeated until the sequence has the required length.

**3. Hand segmentation and preprocessing**

OpenCV is used to isolate the hand region. The segmented frame is converted to grayscale and resized to 299 × 299 pixels before feature extraction.

The segmentation module supports:
- `skin`: HSV-based skin-tone segmentation, intended for bare-hand webcam use.
- `glove`: color-based segmentation intended for the colored gloves in the dataset.

**4. Spatial feature extraction**

Each frame is passed through InceptionV3. The final classification layer is replaced with an identity layer so that the network returns its 2048-dimensional feature representation instead of ImageNet class predictions.

**5. Temporal sequence learning**

The ordered frame representations are grouped into video sequences and passed to the LSTM. The LSTM learns how the visual representation changes over the course of a gesture.

**6. Gesture prediction**

The final LSTM output is passed through a fully connected layer. The model selects the gesture class with the highest score. The application can display the predicted label and probability distribution and provide speech output.

## Model Architecture

### 1. InceptionV3 — Spatial Feature Extraction

InceptionV3 is used as the CNN feature extractor.

| Parameter | Configuration in the current code |
|---|---|
| Backbone | InceptionV3 |
| Pretrained weights | ImageNet |
| Input image size | 299 × 299 |
| Input channels | RGB for CNN inference |
| Output representation | 2048 features per frame |
| Classification head | Replaced with identity layer |
| Purpose | Extract spatial/visual features |

The feature extractor processes frames independently. The output is a sequence of feature vectors, one for each sampled frame.

### 2. LSTM — Temporal Sequence Classification

The LSTM processes the frame-level feature vectors in temporal order.

| Parameter | Configuration in the current code |
|---|---:|
| Input feature size | 2048 |
| Hidden size | 256 |
| Number of LSTM layers | 1 |
| Dropout | 0.2 |
| Output layer | Fully connected |
| Output dimension | Number of selected gesture classes |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Cross-entropy |
| Default epochs | 25 |
| Default batch size | 16 |

The implementation uses the output from the final time step of the LSTM, applies dropout, and passes it through a linear layer to generate class logits. During prediction, the class with the highest score is selected.

### Why combine CNN and LSTM?

A CNN can identify visual patterns in individual frames, but a gesture is often defined by movement across multiple frames. An LSTM can learn the order and temporal relationship of those frame-level features. Combining them allows the model to use both visual appearance and movement information.

## Dataset and Gesture Classes

The project uses the **LSA64 (Argentinian Sign Language Gestures)** dataset.

- Dataset page: https://facundoq.github.io/datasets/lsa64/
- The dataset is associated with Argentinian Sign Language (LSA).
- The dataset contains 64 gesture categories.
- The code includes a mapping for the 64 LSA64 class IDs.
- The original project report describes an experiment using 46 gesture categories.
- The current end-to-end pipeline defaults to four selected classes.

### Default classes in the current pipeline

| Dataset ID | Gesture |
|---:|---|
| 050 | Accept |
| 053 | Appear |
| 024 | Argentina |
| 013 | Away |

### Default data split in the current code

The current pipeline defaults to:
- 8 training videos per class
- 2 test videos per class
- 30 sampled frames per video

For the four default classes, this corresponds to **32 training videos and 8 test videos**, assuming all requested videos are available in the dataset archive.

> The dataset archive itself (`lsa64_cut.zip`) is not bundled in this repository. Download it from the dataset source and follow the dataset owners' academic-use and citation conditions.

## Results and Performance

The repository includes an original project report (`Final Report.pdf`) and a separate prediction log (`result.txt`). They document different evaluation contexts.

### A. Results documented in the original project report

The report compares two ways of representing each video before passing it to the recurrent network.

| Experiment | Input to the RNN | Reported accuracy |
|---|---|---:|
| Approach 1 | Sequence of 46-dimensional CNN class-prediction vectors | 93.3333% |
| Approach 2 | Sequence of 2048-dimensional InceptionV3 pool-layer feature vectors | **95.217%** |

For Approach 2, the report states that **438 out of 460 test gestures** were recognized correctly.

| Evaluation measure | Result |
|---|---:|
| Gesture categories | 46 |
| Test videos per category | 10 |
| Total test videos | 460 |
| Correct predictions | 438 |
| Incorrect predictions | 22 |
| Overall accuracy | **95.217%** |
| Error rate | 4.783% |

The pool-layer representation performed better in the reported experiment. The report attributes this to the larger 2048-dimensional feature representation providing the RNN with more information than the 46-dimensional class-prediction vector.

#### Category-wise accuracy reported for Approach 2

The following values are transcribed from the category-wise accuracy table in `Final Report.pdf`.

| Gesture | Accuracy | Gesture | Accuracy |
|---|---:|---|---:|
| Name | 100% |
| Yogurt | 100% |
| Accept | 90% |
| Man | 100% |
| Drawer | 100% |
| Bathe | 100% |
| Opaque | 90% |
| Country | 100% |
| Water | 90% |
| Red | 100% |
| Call | 100% |
| Colors | 90% |
| Run | 100% |
| Bitter | 100% |
| Perfume | 90% |
| Map | 100% |
| Born | 90% |
| Help | 90% |
| Milk | 100% |
| None | 90% |
| Uruguay | 100% |
| Son | 80% |
| Barbeque | 100% |
| Spaghetti | 100% |
| Patience | 100% |
| Deaf | 90% |
| Enemy | 90% |
| Dance | 90% |
| Rice | 100% |
| To-Land | 100% |
| Yellow | 100% |
| Green | 90% |
| Give | 100% |
| Food | 80% |
| Away | 100% |
| Copy | 100% |
| Coin | 90% |
| Where | 90% |
| Skimmer | 100% |
| Trap | 80% |
| Sweet-Milk | 100% |
| Breakfast | 90% |
| Chewing-Gum | 100% |
| Photo | 100% |
| Thanks | 100% |
| Catch | 90% |

**How to interpret these results:** the report's category-wise table gives accuracy in increments of 10%, consistent with 10 test videos per category. The overall result is the report's stated 438 correct predictions out of 460. These are results documented in the accompanying report; they are not a newly run benchmark of the current four-class PyTorch configuration.

### B. Results in the included `result.txt`

The ZIP also contains a `result.txt` file generated by the current project implementation. It contains the following eight test predictions:

| Actual gesture | Predicted gesture | Correct? |
|---|---|---|
| Accept | Accept | Yes |
| Accept | Accept | Yes |
| Appear | Appear | Yes |
| Appear | Appear | Yes |
| Argentina | Argentina | Yes |
| Argentina | Argentina | Yes |
| Away | Away | Yes |
| Away | Away | Yes |

Summary of the included prediction log:

| Measure | Result |
|---|---:|
| Classes represented | 4 |
| Test predictions in log | 8 |
| Correct predictions in log | 8 |
| Incorrect predictions in log | 0 |
| Accuracy in this log | **100%** |

This 100% figure applies only to the eight entries in the supplied `result.txt`. It is a very small sample and must not be interpreted as the expected accuracy of the model on a larger or unseen dataset.

### Results summary

- **95.217%** — overall accuracy documented in the original report for the 46-class, 460-video experiment using 2048-dimensional CNN pool-layer features.
- **93.3333%** — accuracy documented in the original report for the alternative 46-dimensional CNN prediction representation.
- **100% (8/8)** — accuracy calculated from the eight predictions in the repository's included `result.txt` for the four-class setup.

These numbers describe different experiments and sample sizes. For a fresh, reproducible result, run the current pipeline and use the evaluation output it generates.

## Repository Structure

The ZIP has a top-level launcher folder and a nested folder containing the main implementation.

```text
sign-language-gesture-recognition-master-main/
│
├── README_RUN.md                 # Quick-start notes for camera and web app
├── app.py                        # Root Streamlit launcher
├── live_camera.py                # Root live-camera launcher
├── run.py                        # Root command-line launcher
│
└── sign-language-gesture-recognition-master/
    ├── Final Report.pdf          # Original project report and reported results
    ├── LICENSE                   # Project license
    ├── README.md                 # Original project notes
    ├── app.py                    # Streamlit dashboard
    ├── live_camera.py            # OpenCV webcam recognition application
    ├── diagnose_cam.py            # Camera diagnostics utility
    ├── pipeline.py               # End-to-end workflow
    ├── prepare_data.py            # Extracts and splits dataset videos
    ├── video_to_frame.py          # Samples and preprocesses video frames
    ├── handsegment.py             # Hand segmentation methods
    ├── extract_features.py        # InceptionV3 feature extraction
    ├── predict_spatial.py         # Spatial prediction utility
    ├── rnn_model.py               # LSTM model definition
    ├── rnn_train.py               # LSTM training
    ├── rnn_eval.py                # Model evaluation and prediction log
    ├── rnn_utils.py               # Label loading and sequence preparation
    ├── retrain.py                 # CNN retraining utility
    ├── retrained_labels.txt       # Current four default class labels
    ├── predicted-frames-GlobalPool-train.pkl
    ├── predicted-frames-GlobalPool-test.pkl
    ├── result.txt                 # Included gold/prediction pairs
    └── ...
```

### Important generated files and folders

| File or folder | Purpose |
|---|---|
| `lsa64_cut.zip` | Dataset archive; must be supplied separately |
| `train_videos/` | Extracted training videos |
| `test_videos/` | Extracted test videos |
| `train_frames/` | Preprocessed training frames |
| `test_frames/` | Preprocessed test frames |
| `predicted-frames-GlobalPool-train.pkl` | Training frame feature representations |
| `predicted-frames-GlobalPool-test.pkl` | Test frame feature representations |
| `checkpoints/pool.pth` | Trained LSTM checkpoint |
| `result.txt` | Actual and predicted labels from evaluation |

## Installation

### Requirements

- Python 3
- pip
- Webcam (for live camera recognition)
- LSA64 dataset archive (for training the model)
- Internet connection for downloading pretrained InceptionV3 weights on first use, if they are not cached

### 1. Download or extract the repository

Extract the ZIP archive and open a terminal in the outer project directory:

```bash
cd sign-language-gesture-recognition-master-main
```

### 2. Create a virtual environment

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python packages

The supplied ZIP does not include a `requirements.txt`. Install the main packages used by the current implementation:

```bash
pip install torch torchvision opencv-python numpy pandas streamlit pillow scikit-learn tqdm
```

For desktop speech support on Windows, the live-camera script can use Windows speech facilities. If the `pywin32` integration is required in your environment, install:

```bash
pip install pywin32
```

Install a PyTorch and Torchvision combination compatible with your Python version and hardware. Refer to https://pytorch.org/get-started/locally/ for platform-specific installation commands.

## Dataset Setup

1. Download the LSA64 dataset from the official dataset page.
2. Locate the dataset archive or prepare it in the ZIP layout expected by `prepare_data.py`.
3. Place the archive in the nested implementation directory:

```text
sign-language-gesture-recognition-master-main/
└── sign-language-gesture-recognition-master/
    └── lsa64_cut.zip
```

4. Run the training commands from the nested implementation directory, so the scripts can find `retrained_labels.txt` and create their output folders in the expected location.

The data preparation script selects videos by the numeric gesture ID prefix in each video filename. It sorts matching video filenames, then assigns the first requested videos to training and the following videos to testing.

## Run the Project

**Run commands in this section from the nested implementation directory**, unless a command explicitly uses the root launcher.

```bash
cd sign-language-gesture-recognition-master
```

### 1. Launch the live camera application

```bash
python live_camera.py
```

Or use the root-level launcher from the outer directory:

```bash
python run.py camera
```

The camera application loads the trained checkpoint from:

```text
checkpoints/pool.pth
```

If the checkpoint does not exist, train the model first.

### 2. Launch the Streamlit web application

From the nested implementation directory:

```bash
streamlit run app.py
```

Or from the outer directory:

```bash
python run.py app
```

The dashboard includes:
- Live Camera & Voice
- Video File Demo
- Performance & Results
- Train & Pipeline

The dashboard can process video files, show prediction outputs, and run the training pipeline through its interface.

## Train the Model

### Run the complete pipeline

From the nested implementation directory:

```bash
python pipeline.py
```

The default pipeline uses:
- Classes: `Accept`, `Appear`, `Argentina`, `Away`
- Training videos per class: 8
- Test videos per class: 2
- Frames per video: 30
- LSTM epochs: 25
- Batch size: 16

The pipeline performs the following steps:

1. **Prepare data:** extracts selected videos from `lsa64_cut.zip` into training and test folders.
2. **Extract frames:** samples 30 frames per video and applies hand segmentation.
3. **Extract CNN features:** runs InceptionV3 and stores the 2048-dimensional frame features in pickle files.
4. **Train LSTM:** trains the temporal classifier and saves the model checkpoint.
5. **Evaluate:** predicts the test labels, prints evaluation metrics, and writes `result.txt`.

### Customize the pipeline

For example, to train on a different selection of LSA64 classes:

```bash
python pipeline.py --zip_path lsa64_cut.zip --classes Accept Appear Argentina Away --train_count 8 --test_count 2 --frames 30 --epochs 25 --batch_size 16
```

The data-preparation code includes a mapping for 64 LSA64 gesture IDs. The default configuration uses only four classes; selecting more classes increases the classification task and requires enough videos for every selected class.

## Evaluate the Model

After training, evaluate the saved model on the test feature file:

```bash
python rnn_eval.py predicted-frames-GlobalPool-test.pkl pool.pth
```

The evaluation script:
- Loads the class labels.
- Loads the saved LSTM checkpoint.
- Predicts a class for each test video sequence.
- Calculates overall test accuracy.
- Prints a classification report (precision, recall, F1-score, and support).
- Writes actual and predicted labels to `result.txt`.

You can also use the root-level convenience command:

```bash
python run.py eval
```

## Application Controls

### Desktop webcam application

| Key | Action |
|---|---|
| `SPACE` | Capture a 30-frame gesture sequence and run prediction |
| `C` | Toggle continuous recognition mode |
| `M` | Switch between skin and glove segmentation |
| `Q` or `ESC` | Close the camera application |

### Segmentation modes

| Mode | Intended use |
|---|---|
| Skin | Bare hands in webcam input |
| Glove | Colored gloves similar to those used in the LSA64 recordings |

The quality of segmentation depends on lighting, background, skin/glove color, and camera conditions.

## Configuration

The pipeline's main options are:

| Argument | Default | Meaning |
|---|---|---|
| `--zip_path` | `lsa64_cut.zip` | Path to dataset archive |
| `--classes` | `Accept Appear Argentina Away` | Gesture classes to include |
| `--train_count` | `8` | Training videos per class |
| `--test_count` | `2` | Test videos per class |
| `--frames` | `30` | Frames sampled per video |
| `--epochs` | `25` | LSTM training epochs |
| `--batch_size` | `16` | Training batch size |

Show the available pipeline arguments with:

```bash
python pipeline.py --help
```

## Limitations and Future Improvements

### Current limitations

- The default pipeline is configured for four gesture classes, even though the dataset mapping contains 64 classes.
- The included `result.txt` contains only eight test predictions. This is insufficient to estimate generalization performance reliably.
- The original report's 95.217% result belongs to a separate 46-class experiment and should not be treated as a benchmark for the current four-class configuration.
- The camera-based system can be sensitive to lighting, background, camera angle, hand position, and segmentation quality.
- The current project recognizes isolated gestures. It does not provide full continuous sign-language sentence translation.
- The browser camera snapshot route uses a still captured frame to form the input sequence; this does not preserve the same motion information as a true video sequence.

### Future improvements

- Train and evaluate on a larger, balanced selection of all 64 LSA64 classes.
- Use a larger and more varied test set, including different signers and recording conditions.
- Add cross-validation and report per-class precision, recall, F1-score, and confusion matrices.
- Improve hand detection and segmentation to work under varied lighting and backgrounds.
- Use true webcam frame sequences in the browser interface.
- Explore an end-to-end CNN-LSTM architecture that jointly optimizes spatial and temporal representations.
- Extend isolated gesture recognition toward continuous sign recognition and sentence-level interpretation.

## References

1. **LSA64 — Argentinian Sign Language Gestures dataset:** https://facundoq.github.io/datasets/lsa64/
2. **Original project publication:** *Sign Language Gesture Recognition from Video Sequences Using RNN and CNN*. Springer chapter: https://link.springer.com/chapter/10.1007/978-981-10-7566-7_63
3. **Original project report:** `Final Report.pdf`, included in the repository ZIP.

If you use this project or the dataset in academic work, cite the original publication and follow the LSA64 dataset's usage and citation requirements.

## License

Refer to the `LICENSE` file included in the nested project directory for the software license and applicable terms. The LSA64 dataset has its own usage conditions; the project license does not replace the dataset's terms.

---

<p align="center">
  <strong>Sign Language Gesture Recognition from Video Sequences</strong><br>
  CNN for spatial features · LSTM for temporal features · OpenCV for vision processing
</p>
