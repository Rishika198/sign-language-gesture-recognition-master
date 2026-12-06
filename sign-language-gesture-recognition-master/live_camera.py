"""
live_camera.py
Real-time Sign Language Gesture Recognition using Live Webcam and Voice Output.
Features:
  - Live OpenCV camera stream with hand segmentation PIP inset
  - Continuous sliding-window or trigger-based (Spacebar) gesture recognition
  - Audio speech feedback announcing the recognized sign aloud (Windows SAPI)
  - Color-glove and Natural-skin segmentation modes
"""
import os
import sys
import time
import threading
from collections import deque
import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.models as models
import torchvision.transforms as transforms

import handsegment as hs
from rnn_model import SignLanguageLSTM
from rnn_utils import load_labels


# Voice Audio Output (Text-to-Speech)
def speak_async(text):
    """Speaks text in a non-blocking background thread using Windows speech API."""
    def _run():
        # Try win32com SAPI
        try:
            import win32com.client
            import pythoncom
            pythoncom.CoInitialize()
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Speak(text)
            pythoncom.CoUninitialize()
            return
        except Exception:
            pass

        # Fallback to PowerShell SAPI
        try:
            import subprocess
            cmd = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')"
            subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                           timeout=5)
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


class SignLanguageCameraApp:
    def __init__(self, checkpoint_path="checkpoints/pool.pth", max_frames=30, camera_index=0, seg_mode='skin'):
        self.max_frames = max_frames
        self.camera_index = camera_index
        self.seg_mode = seg_mode

        # Resolve paths
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if not os.path.isabs(checkpoint_path):
            checkpoint_path = os.path.join(script_dir, checkpoint_path)

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found at: {checkpoint_path}. Train the model first!")

        print(f"Loading checkpoint: {checkpoint_path}")
        self.checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.labels = self.checkpoint.get('labels', load_labels())
        self.rev_labels = {v: k.capitalize() for k, v in self.labels.items()}
        self.num_classes = len(self.labels)
        feature_dim = self.checkpoint.get('input_size', 2048)

        # Load CNN (InceptionV3)
        print("Initializing InceptionV3 CNN...")
        self.cnn = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
        self.cnn.fc = torch.nn.Identity()
        self.cnn.eval()

        # Load LSTM
        print("Initializing LSTM temporal network...")
        self.lstm = SignLanguageLSTM(input_size=feature_dim, hidden_size=256, num_classes=self.num_classes)
        self.lstm.load_state_dict(self.checkpoint['model_state_dict'])
        self.lstm.eval()

        # Transform
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Buffer
        self.frame_buffer = deque(maxlen=self.max_frames)
        self.is_recording = False
        self.record_frames = []
        self.continuous_mode = False

        # Predictions
        self.current_prediction = "None"
        self.current_confidence = 0.0
        self.last_spoken_label = ""
        self.last_spoken_time = 0.0
        self.speech_cooldown = 2.5  # seconds between repeated vocal announcements

    def predict_sequence(self, frames_list):
        if len(frames_list) < 5:
            return "None", 0.0, {}

        # If fewer than max_frames, pad by repeating last
        frames = list(frames_list)
        while len(frames) < self.max_frames:
            frames.append(frames[-1])
        frames = frames[:self.max_frames]

        images = [self.transform(Image.fromarray(f).convert('RGB')) for f in frames]
        tensors = torch.stack(images)

        with torch.no_grad():
            features = self.cnn(tensors)  # (seq_len, 2048)
            seq_input = features.unsqueeze(0)  # (1, seq_len, 2048)
            logits = self.lstm(seq_input)
            probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

        pred_idx = int(np.argmax(probs))
        pred_label = self.rev_labels.get(pred_idx, f"Class {pred_idx}")
        confidence = float(probs[pred_idx] * 100.0)

        probs_dict = {self.rev_labels.get(i, f"Class {i}"): float(probs[i]) for i in range(len(probs))}
        return pred_label, confidence, probs_dict

    def _open_camera(self):
        """Attempts to open the camera using multiple Windows backends (DirectShow first) and indices."""
        backends = [
            (cv2.CAP_DSHOW, "DirectShow (DSHOW)"),
            (cv2.CAP_MSMF, "Media Foundation (MSMF)"),
            (cv2.CAP_ANY, "Default (ANY)")
        ]
        indices_to_try = [self.camera_index] + [i for i in [0, 1, 2] if i != self.camera_index]

        for backend, b_name in backends:
            for idx in indices_to_try:
                print(f"Attempting camera {idx} via {b_name}...")
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    # Set standard resolution
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    ret, test_frame = cap.read()
                    if ret and test_frame is not None and test_frame.size > 0:
                        h, w = test_frame.shape[:2]
                        print(f"Camera opened successfully! Index: {idx}, Backend: {b_name}, Resolution: {w}x{h}")
                        self.camera_index = idx
                        return cap
                    cap.release()
        return None

    def run(self):
        print("\nOpening camera...")
        cap = self._open_camera()
        if cap is None or not cap.isOpened():
            print(f"Error: Could not open any camera device.")
            print("Troubleshooting tips:")
            print("  1. Check Windows Privacy Settings -> Camera -> Allow desktop apps to access camera.")
            print("  2. Ensure no other application (Zoom, Teams, Chrome) is currently using the webcam.")
            print("  3. Check if your laptop has a physical privacy slider or camera toggle button (e.g. F8/F10).")
            return

        print("=" * 60)
        print(" LIVE SIGN LANGUAGE GESTURE CAMERA")
        print(" Controls:")
        print("   [SPACE] : Record a gesture sequence (30 frames)")
        print("   [C]     : Toggle continuous live recognition")
        print("   [M]     : Toggle Hand Segmentation mode ('skin' vs 'glove')")
        print("   [Q/ESC] : Quit")
        print("=" * 60)

        prev_time = time.time()
        fps = 0.0
        frame_counter = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # Mirror view
            h, w, _ = frame.shape

            # Calculate FPS
            curr_time = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(curr_time - prev_time, 1e-4))
            prev_time = curr_time
            frame_counter += 1

            # Apply Hand Segmentation
            seg_frame = hs.handsegment(frame, mode=self.seg_mode)
            seg_gray = cv2.cvtColor(seg_frame, cv2.COLOR_BGR2GRAY)

            # Store in rolling buffer
            self.frame_buffer.append(seg_gray)

            # Handle Spacebar Recording
            if self.is_recording:
                self.record_frames.append(seg_gray)
                progress = len(self.record_frames) / float(self.max_frames)

                # Draw recording indicator
                cv2.circle(frame, (35, 45), 12, (0, 0, 255), -1)
                cv2.putText(frame, f"RECORDING GESTURE... {int(progress * 100)}%",
                            (60, 52), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 255), 2)

                # Progress Bar
                cv2.rectangle(frame, (30, 75), (w - 30, 85), (80, 80, 80), -1)
                cv2.rectangle(frame, (30, 75), (int(30 + (w - 60) * progress), 85), (0, 0, 255), -1)

                if len(self.record_frames) >= self.max_frames:
                    self.is_recording = False
                    pred_label, conf, _ = self.predict_sequence(self.record_frames)
                    self.current_prediction = pred_label
                    self.current_confidence = conf

                    # Vocal speech announcement
                    print(f"Recognized: {pred_label} ({conf:.1f}%)")
                    speak_async(f"{pred_label}")
                    self.last_spoken_label = pred_label
                    self.last_spoken_time = time.time()
                    self.record_frames = []

            # Continuous Sliding Mode
            elif self.continuous_mode and frame_counter % 12 == 0 and len(self.frame_buffer) >= 20:
                pred_label, conf, _ = self.predict_sequence(self.frame_buffer)
                self.current_prediction = pred_label
                self.current_confidence = conf

                # Speak out if high confidence and cooldown elapsed
                if conf >= 75.0:
                    now = time.time()
                    if pred_label != self.last_spoken_label or (now - self.last_spoken_time) > self.speech_cooldown:
                        print(f"Detected: {pred_label} ({conf:.1f}%)")
                        speak_async(pred_label)
                        self.last_spoken_label = pred_label
                        self.last_spoken_time = now

            # --- HUD Overlay ---
            # Header Box
            cv2.rectangle(frame, (0, 0), (w, 65), (20, 20, 20), -1)

            # Prediction display
            pred_text = f"Sign: {self.current_prediction}"
            conf_text = f"Confidence: {self.current_confidence:.1f}%" if self.current_prediction != "None" else ""
            cv2.putText(frame, pred_text, (20, 42), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 255, 128), 2)
            if conf_text:
                cv2.putText(frame, conf_text, (380, 42), cv2.FONT_HERSHEY_DUPLEX, 0.7, (200, 200, 200), 1)

            # Inset Picture-In-Picture for Segmentation (Top-Right)
            pip_w, pip_h = 160, 120
            pip_img = cv2.resize(seg_gray, (pip_w, pip_h))
            pip_bgr = cv2.cvtColor(pip_img, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(pip_bgr, (0, 0), (pip_w - 1, pip_h - 1), (0, 255, 128), 2)
            cv2.putText(pip_bgr, f"Mask ({self.seg_mode})", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 128), 1)
            frame[75:75 + pip_h, w - pip_w - 15:w - 15] = pip_bgr

            # Bottom Status Bar
            cv2.rectangle(frame, (0, h - 35), (w, h), (25, 25, 25), -1)
            mode_desc = "Continuous" if self.continuous_mode else "Manual ([SPACE] to record)"
            info_str = f"Mode: {mode_desc} | Seg: {self.seg_mode.upper()} [M] | FPS: {fps:.0f} | [Q] Quit"
            cv2.putText(frame, info_str, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

            cv2.imshow("Sign Language Recognition - Live Camera", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):  # 'q' or ESC
                break
            elif key == ord(' '):  # Spacebar
                if not self.is_recording:
                    self.is_recording = True
                    self.record_frames = []
                    speak_async("Recording gesture")
            elif key in (ord('c'), ord('C')):  # Toggle continuous mode
                self.continuous_mode = not self.continuous_mode
                status_msg = "Continuous mode enabled" if self.continuous_mode else "Manual mode enabled"
                speak_async(status_msg)
            elif key in (ord('m'), ord('M')):  # Toggle segmentation mode
                self.seg_mode = 'glove' if self.seg_mode == 'skin' else 'skin'
                speak_async(f"{self.seg_mode} mode")

        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Live Camera Sign Language Recognition with Voice Feedback")
    parser.add_argument('--checkpoint', default="checkpoints/pool.pth", help="Model checkpoint path")
    parser.add_argument('--mode', choices=['skin', 'glove'], default='skin', help="Hand segmentation mode")
    parser.add_argument('--camera', type=int, default=0, help="Camera index")
    args = parser.parse_args()

    app = SignLanguageCameraApp(checkpoint_path=args.checkpoint, camera_index=args.camera, seg_mode=args.mode)
    app.run()
