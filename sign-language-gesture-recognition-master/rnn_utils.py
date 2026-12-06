"""
rnn_utils.py
Utilities used by RNN training and evaluation scripts.
Modernized to use PyTorch, scikit-learn, and NumPy without tflearn.
"""
from collections import deque
from sklearn.model_selection import train_test_split
import numpy as np
import pickle
import os
import torch
from rnn_model import SignLanguageLSTM


def load_labels(label_file="retrained_labels.txt"):
    """Load labels from label text file into a dictionary {lowercase_name: index}"""
    if not os.path.exists(label_file):
        # Fallback to file in the same directory as this module
        script_dir = os.path.dirname(os.path.abspath(__file__))
        fallback = os.path.join(script_dir, label_file)
        if os.path.exists(fallback):
            label_file = fallback
        else:
            raise FileNotFoundError(f"Label file not found: {label_file}")
    labels = {}
    count = 0
    with open(label_file, 'r') as fin:
        for line in fin:
            clean = line.strip()
            if clean:
                labels[clean.lower()] = count
                count += 1
    return labels


def get_data(input_data_dump, num_frames_per_video=None, labels=None, ifTrain=True):
    """
    Get sequences of frame features from our saved pickle dump.
    Returns:
      ifTrain: (X_train, X_test, y_train, y_test)
      else:    (X, y)
    """
    if labels is None:
        labels = load_labels("retrained_labels.txt")

    if not os.path.exists(input_data_dump):
        raise FileNotFoundError(f"Pickle dump not found: {input_data_dump}")

    with open(input_data_dump, 'rb') as fin:
        frames = pickle.load(fin)

    # Infer or verify num_frames_per_video
    if num_frames_per_video is None or num_frames_per_video <= 0:
        if len(frames) > 0 and len(frames[0]) >= 3:
            num_frames_per_video = frames[0][2]
        else:
            num_frames_per_video = 30

    X = []
    y = []
    temp_list = []

    for i, frame in enumerate(frames):
        features = frame[0]
        actual_name = str(frame[1]).strip().lower()

        if actual_name not in labels:
            continue

        numeric_label = labels[actual_name]
        temp_list.append(features)

        if len(temp_list) == num_frames_per_video:
            X.append(np.array(temp_list, dtype=np.float32))
            y.append(numeric_label)
            temp_list = []

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    print("\n--- Dataset Info ---")
    print("Class mapping:")
    for k, v in sorted(labels.items(), key=lambda item: item[1]):
        print(f"  {k} -> {v}")
    print(f"Dataset shape: X={X.shape}, y={y.shape}")

    if ifTrain:
        if len(X) >= 4:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
            )
        else:
            X_train, X_test, y_train, y_test = X, X, y, y
        return X_train, X_test, y_train, y_test
    else:
        return X, y


def get_network_wide(frames, input_size, num_classes):
    """Factory creating the wide LSTM architecture"""
    return SignLanguageLSTM(input_size=input_size, hidden_size=256, num_classes=num_classes, dropout=0.2)
