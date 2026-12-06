"""
app.py
Interactive Streamlit Web Dashboard for Real-Time Sign Language Gesture Recognition.
Features:
  - Live Webcam & Voice Speech Output (tells you the recognized gesture)
  - Video preview and OpenCV hand-segmentation comparison
  - Real-time gesture prediction with confidence breakdown
  - Evaluation results & metrics viewer
  - Live model training control panel
"""
import os
import sys

# Auto-launch Streamlit if executed directly via `python app.py`
if __name__ == '__main__':
    try:
        from streamlit.runtime import exists
        if not exists():
            import streamlit.web.cli as stcli
            sys.argv = ["streamlit", "run", os.path.abspath(__file__)] + sys.argv[1:]
            sys.exit(stcli.main())
    except ImportError:
        pass

import cv2
import torch
import numpy as np
import pandas as pd
import subprocess
import streamlit as st
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

import handsegment as hs
from rnn_model import SignLanguageLSTM
from rnn_utils import load_labels
from prepare_data import LSA64_SIGNS

# Set page config
st.set_page_config(
    page_title="Sign Language Gesture Recognition",
    page_icon="🤟",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .pred-badge {
        font-size: 2.2rem;
        font-weight: bold;
        color: #1B5E20;
        background-color: #E8F5E9;
        padding: 12px 25px;
        border-radius: 10px;
        display: inline-block;
        border: 2px solid #81C784;
    }
</style>
""", unsafe_allow_html=True)


def speak_browser(text):
    """Speaks out text in the user's browser using HTML5 Web Speech API."""
    speech_html = f"""
    <script>
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            var utterance = new SpeechSynthesisUtterance("{text}");
            utterance.rate = 0.95;
            utterance.pitch = 1.0;
            window.speechSynthesis.speak(utterance);
        }}
    </script>
    """
    st.components.v1.html(speech_html, height=0)


@st.cache_resource
def load_cnn():
    model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.eval()
    return model


@st.cache_resource
def load_lstm(checkpoint_path="checkpoints/pool.pth"):
    if not os.path.exists(checkpoint_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        fallback = os.path.join(script_dir, checkpoint_path)
        if os.path.exists(fallback):
            checkpoint_path = fallback
        else:
            return None, None
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    labels = checkpoint.get('labels', load_labels())
    num_classes = len(labels)
    feature_dim = checkpoint.get('input_size', 2048)
    model = SignLanguageLSTM(input_size=feature_dim, hidden_size=256, num_classes=num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, labels


def process_video(video_path, max_frames=30, seg_mode='skin'):
    cap = cv2.VideoCapture(video_path)
    frames_raw = []
    frames_seg = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames_raw.append(frame)
    cap.release()

    if not frames_raw:
        return [], []

    # Sample max_frames
    if len(frames_raw) >= max_frames:
        step = len(frames_raw) / float(max_frames)
        indices = [int(i * step) for i in range(max_frames)]
    else:
        indices = list(range(len(frames_raw)))
        while len(indices) < max_frames:
            indices.append(len(frames_raw) - 1)

    sampled_raw = [frames_raw[i] for i in indices]
    for f in sampled_raw:
        seg = hs.handsegment(f, mode=seg_mode)
        gray = cv2.cvtColor(seg, cv2.COLOR_BGR2GRAY)
        frames_seg.append(gray)

    return sampled_raw, frames_seg


def predict_sequence(frames_seg, cnn_model, lstm_model, labels):
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    images = [transform(Image.fromarray(f).convert('RGB')) for f in frames_seg]
    tensors = torch.stack(images)

    with torch.no_grad():
        features = cnn_model(tensors)  # (seq_len, 2048)
        seq_input = features.unsqueeze(0)  # (1, seq_len, 2048)
        logits = lstm_model(seq_input)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

    rev_labels = {v: k.capitalize() for k, v in labels.items()}
    pred_idx = int(np.argmax(probs))
    pred_label = rev_labels.get(pred_idx, f"Class {pred_idx}")
    confidence = float(probs[pred_idx] * 100.0)

    class_probs = {rev_labels.get(i, f"Class {i}"): float(probs[i]) for i in range(len(probs))}
    return pred_label, confidence, class_probs


# Main UI Header
st.markdown('<div class="main-header">🤟 Sign Language Gesture Recognition</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Live Camera & Spatial-Temporal Deep Learning (CNN + RNN) with Voice Speech Feedback</div>', unsafe_allow_html=True)

# Navigation
tabs = st.tabs([
    "📹 Live Camera & Voice",
    "🎯 Video File Demo",
    "📊 Performance & Results",
    "⚙️ Train & Pipeline"
])

# --- TAB 1: Live Camera & Voice ---
with tabs[0]:
    st.subheader("📹 Real-Time Camera Gesture Recognition & Speech Output")

    col_cam_left, col_cam_right = st.columns([1, 1])

    with col_cam_left:
        st.write("### 1. Launch Desktop 30 FPS Live Camera")
        st.write("For continuous high-speed recognition with real-time HUD and vocal announcements:")

        seg_choice = st.radio("Hand Detection Mode:", ["Natural Skin Tone (Webcam)", "Color Gloves (LSA64 Dataset)"])
        mode_param = "skin" if "Skin" in seg_choice else "glove"

        if st.button("🔴 Launch Fullscreen Live Camera Window", type="primary", use_container_width=True):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            live_script = os.path.join(script_dir, "live_camera.py")
            subprocess.Popen([sys.executable, live_script, "--mode", mode_param])
            st.success("Live Camera window launched! Check your taskbar for the camera window.")
            st.info("Controls inside camera: Press [SPACE] to record sign, [C] for continuous recognition, [M] to toggle mode, [Q] to quit.")

        st.markdown("---")
        st.write("### 2. Browser Webcam Snapshot")
        st.write("Capture a hand sign using your webcam:")
        cam_photo = st.camera_input("Hold your sign in front of the camera and snap:")

    with col_cam_right:
        if cam_photo is not None:
            # Read image
            bytes_data = cam_photo.getvalue()
            cv_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

            st.write("### 3. Hand Segmentation & Recognition")
            seg_img = hs.handsegment(cv_img, mode=mode_param)
            seg_gray = cv2.cvtColor(seg_img, cv2.COLOR_BGR2GRAY)

            c_vis1, c_vis2 = st.columns(2)
            with c_vis1:
                st.image(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB), caption="Captured Frame", use_container_width=True)
            with c_vis2:
                st.image(seg_gray, caption="Isolated Hand Mask", use_container_width=True)

            # Replicate single frame to 30 frames for temporal sequence input
            frames_seq = [seg_gray] * 30

            with st.spinner("Classifying gesture & preparing speech..."):
                cnn = load_cnn()
                lstm, labels = load_lstm()

                if lstm is not None:
                    pred_label, conf, class_probs = predict_sequence(frames_seq, cnn, lstm, labels)

                    st.markdown("### Detected Sign:")
                    st.markdown(f'<div class="pred-badge">{pred_label}</div>', unsafe_allow_html=True)
                    st.metric("Confidence", f"{conf:.2f}%")

                    # Speak out loud through the browser!
                    speak_browser(f"{pred_label}")
                    st.success(f"🔊 Spoken out loud: **'{pred_label}'**")

                    st.write("**Prediction Probabilities:**")
                    prob_df = pd.DataFrame(
                        list(class_probs.items()),
                        columns=["Gesture", "Probability"]
                    ).sort_values("Probability", ascending=False)
                    st.bar_chart(prob_df.set_index("Gesture"))
                else:
                    st.error("Model weights not found. Please train the model in the Pipeline tab first.")

# --- TAB 2: Video File Demo ---
with tabs[1]:
    st.subheader("Gesture Video Inference")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.write("### 1. Select Video Source")
        source_type = st.radio("Choose input method:", ["Sample Test Video", "Upload MP4 Video"])

        video_path = None
        true_label = None

        if source_type == "Sample Test Video":
            test_videos = []
            script_dir = os.path.dirname(os.path.abspath(__file__))
            test_dir = 'test_videos' if os.path.exists('test_videos') else os.path.join(script_dir, 'test_videos')
            if os.path.exists(test_dir):
                for root, _, files in os.walk(test_dir):
                    for f in sorted(files):
                        if f.endswith('.mp4'):
                            gesture = os.path.basename(root)
                            test_videos.append((gesture, os.path.join(root, f)))

            if test_videos:
                options = [f"{g} - {os.path.basename(p)}" for g, p in test_videos]
                selected = st.selectbox("Select sample video:", options)
                idx = options.index(selected)
                true_label, video_path = test_videos[idx]
            else:
                st.warning("No test videos extracted yet. Run the pipeline in the 'Train & Pipeline' tab.")
        else:
            uploaded_file = st.file_uploader("Upload an MP4 sign video", type=['mp4'])
            if uploaded_file is not None:
                os.makedirs("temp_uploads", exist_ok=True)
                video_path = os.path.join("temp_uploads", uploaded_file.name)
                with open(video_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

    with col2:
        if video_path and os.path.exists(video_path):
            st.write("### 2. Video Preview")
            st.video(video_path)

            if true_label:
                st.info(f"**Ground Truth Label:** {true_label}")

            seg_mode_vid = "glove" if ("050_" in video_path or "024_" in video_path or "053_" in video_path or "013_" in video_path) else "skin"

            if st.button("🚀 Run Gesture Recognition", type="primary", use_container_width=True):
                with st.spinner("Extracting frames & hand segmentation..."):
                    sampled_raw, frames_seg = process_video(video_path, max_frames=30, seg_mode=seg_mode_vid)

                if not frames_seg:
                    st.error("Failed to extract frames from video.")
                else:
                    st.write("### 3. Hand Segmentation Visualizer")
                    col_raw, col_seg = st.columns(2)
                    mid_idx = len(sampled_raw) // 2
                    with col_raw:
                        st.image(cv2.cvtColor(sampled_raw[mid_idx], cv2.COLOR_BGR2RGB),
                                 caption="Original Video Frame", use_container_width=True)
                    with col_seg:
                        st.image(frames_seg[mid_idx],
                                 caption="OpenCV Hand Segmented (Grayscale Mask)", use_container_width=True)

                    with st.spinner("Classifying temporal sequence through CNN + LSTM..."):
                        cnn = load_cnn()
                        lstm, labels = load_lstm()

                        if lstm is None:
                            st.error("Model checkpoint not found. Please train the model first in the Pipeline tab.")
                        else:
                            pred_label, conf, class_probs = predict_sequence(frames_seg, cnn, lstm, labels)

                            st.write("### 4. Classification Results")
                            res_col1, res_col2 = st.columns([1, 1])

                            with res_col1:
                                st.markdown(f'<div class="pred-badge">{pred_label}</div>', unsafe_allow_html=True)
                                st.metric("Confidence", f"{conf:.2f}%")
                                speak_browser(pred_label)
                                if true_label:
                                    is_correct = pred_label.lower() == true_label.lower()
                                    if is_correct:
                                        st.success("✅ Prediction Matches Ground Truth!")
                                    else:
                                        st.warning(f"Prediction differs from Ground Truth ({true_label})")

                            with res_col2:
                                st.write("**Probability Distribution:**")
                                prob_df = pd.DataFrame(
                                    list(class_probs.items()),
                                    columns=["Gesture", "Probability"]
                                ).sort_values("Probability", ascending=False)
                                st.bar_chart(prob_df.set_index("Gesture"))

# --- TAB 3: Performance & Results ---
with tabs[2]:
    st.subheader("Model Performance & Test Results")

    res_file = "result.txt" if os.path.exists("result.txt") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "result.txt")
    if os.path.exists(res_file):
        with open(res_file, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        if len(lines) > 1:
            data = [l.split() for l in lines[1:] if len(l.split()) >= 2]
            df_res = pd.DataFrame(data, columns=["Ground Truth", "Predicted"])
            df_res["Correct"] = df_res["Ground Truth"] == df_res["Predicted"]
            acc = 100.0 * df_res["Correct"].sum() / len(df_res)

            m1, m2, m3 = st.columns(3)
            m1.metric("Overall Test Accuracy", f"{acc:.2f}%")
            m2.metric("Total Test Samples", len(df_res))
            m3.metric("Correct Predictions", df_res["Correct"].sum())

            st.write("#### Detailed Test Predictions Log:")
            st.dataframe(df_res, use_container_width=True)
    else:
        st.info("No result.txt found yet. Run the pipeline to evaluate the model.")

# --- TAB 4: Train & Pipeline ---
with tabs[3]:
    st.subheader("Execution & Training Pipeline")
    st.write("Configure and execute the complete Sign Language pipeline on LSA64.")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        default_classes = ['Accept', 'Appear', 'Argentina', 'Away']
        avail_classes = sorted(list(set(LSA64_SIGNS.values())))
        sel_classes = st.multiselect("Select Gesture Classes:", avail_classes, default=default_classes)
        train_count = st.slider("Train Videos per Class", min_value=2, max_value=40, value=8)
        test_count = st.slider("Test Videos per Class", min_value=1, max_value=10, value=2)

    with col_p2:
        epochs = st.slider("LSTM Training Epochs", min_value=5, max_value=50, value=25)
        frames_per_vid = st.slider("Frames sampled per video", min_value=10, max_value=60, value=30)
        batch_sz = st.selectbox("Batch Size", [8, 16, 32], index=1)

    if st.button("▶️ Run Complete Pipeline", type="primary"):
        if not sel_classes:
            st.error("Please select at least one class.")
        else:
            import pipeline
            with st.status("Running pipeline steps...", expanded=True) as status:
                st.write("Step 1: Extracting video samples from dataset...")
                pipeline.prepare_dataset(
                    zip_path='lsa64_cut.zip',
                    target_classes=sel_classes,
                    train_per_class=train_count,
                    test_per_class=test_count
                )

                st.write("Step 2: Processing frames & hand segmentation...")
                pipeline.extract_frames_func('train_videos', 'train_frames', max_frames=frames_per_vid)
                pipeline.extract_frames_func('test_videos', 'test_frames', max_frames=frames_per_vid)

                st.write("Step 3: Extracting InceptionV3 features...")
                pipeline.extract_features('train_frames', 'predicted-frames-GlobalPool-train.pkl', batch_size=32)
                pipeline.extract_features('test_frames', 'predicted-frames-GlobalPool-test.pkl', batch_size=32)

                st.write("Step 4: Training LSTM model...")
                pipeline.train_rnn_func(
                    input_data_dump='predicted-frames-GlobalPool-train.pkl',
                    model_file='pool.pth',
                    epochs=epochs,
                    batch_size=batch_sz
                )

                st.write("Step 5: Evaluating test accuracy...")
                acc, _, _ = pipeline.eval_rnn_func(
                    input_data_dump='predicted-frames-GlobalPool-test.pkl',
                    model_file='pool.pth'
                )

                status.update(label=f"Pipeline Completed! Test Accuracy: {acc:.2f}%", state="complete")
            st.success(f"Pipeline finished! Model trained and saved. Test Accuracy: {acc:.2f}%")
