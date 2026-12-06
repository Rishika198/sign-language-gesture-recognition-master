# Sign Language Gesture Recognition (CNN + RNN)

## Live Camera & Voice Feature

This project implements real-time Sign Language Gesture Recognition using **InceptionV3 CNN** + **LSTM RNN** on the **Argentinian Sign Language (LSA64)** dataset, featuring **live webcam support** and **voice speech feedback** that speaks out recognized signs aloud.

---

### 1. Launch the Live Camera with Voice Output (Recommended)

Run the desktop real-time OpenCV camera app:
```bash
python run.py camera
```
*(Or run `python live_camera.py`)*

#### Live Camera Controls:
- **`[SPACEBAR]`**: Record a gesture sequence (30 frames). The model predicts the sign, displays it in large text on screen, and **speaks it aloud** through your speakers!
- **`[C]`**: Toggle **Continuous Live Mode** for automated real-time recognition.
- **`[M]`**: Toggle Hand Segmentation mode between **Skin Tone** (for bare hands on webcam) and **Glove Mode** (for LSA64 colored gloves).
- **`[Q]` or `[ESC]`**: Exit camera window.

---

### 2. Launch the Web Application (Browser Camera & Demos)

To open the interactive browser dashboard:
```bash
streamlit run app.py
```
*(Or run `python app.py` or `python run.py app`)*

Features inside the Web Dashboard:
- **📹 Live Camera & Voice Tab:**
  - Launch fullscreen desktop camera with one click.
  - Snap gestures directly with your browser webcam (`st.camera_input`) and hear the prediction spoken aloud through HTML5 Text-to-Speech!
- **🎯 Video File Demo Tab:**
  - Preview any video from the test set or upload an `.mp4`.
  - View side-by-side OpenCV hand segmentation and classification probabilities.
- **📊 Performance & Results Tab:**
  - View test evaluation metrics and predictions log (`result.txt`).
- **⚙️ Train & Pipeline Tab:**
  - Retrain on any of the 64 LSA64 sign language classes.
