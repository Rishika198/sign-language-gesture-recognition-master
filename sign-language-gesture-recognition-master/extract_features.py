"""
extract_features.py
Extracts 2048-dimensional CNN features (InceptionV3 GlobalPool) for every frame in frames_folder.
Saves features to a pickle file compatible with the LSTM RNN model.
"""
import os
import sys
import pickle
import argparse
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm


def get_inception_model(device='cpu'):
    print("Loading InceptionV3 model...")
    model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
    # Replace final FC layer with Identity to obtain 2048-dim pooling representation
    model.fc = torch.nn.Identity()
    model.eval()
    model.to(device)
    return model


def extract_features(frames_folder, output_pkl, batch_size=32, device='cpu'):
    frames_folder = os.path.abspath(frames_folder)
    if not os.path.exists(frames_folder):
        raise FileNotFoundError(f"Frames folder not found: {frames_folder}")

    model = get_inception_model(device)

    # Standard InceptionV3 image transformation
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    labels = sorted([d for d in os.listdir(frames_folder) if os.path.isdir(os.path.join(frames_folder, d))])
    print(f"Found {len(labels)} classes in {frames_folder}: {labels}")

    all_predictions = []

    for label in labels:
        label_dir = os.path.join(frames_folder, label)
        frame_files = sorted([f for f in os.listdir(label_dir) if f.endswith(('.jpeg', '.jpg', '.png'))])
        if not frame_files:
            continue

        # Group frames by video base name
        videos = {}
        for f in frame_files:
            # video filename format: {videobase}_frame_{idx}.jpeg
            video_base = f.rsplit('_frame_', 1)[0]
            if video_base not in videos:
                videos[video_base] = []
            videos[video_base].append(f)

        print(f"\nProcessing class '{label}': {len(videos)} videos ({len(frame_files)} total frames)")

        for video_base, v_frames in tqdm(videos.items(), desc=f"Videos in {label}", ascii=True):
            v_frames.sort()
            frame_images = []
            for vf in v_frames:
                frame_path = os.path.join(label_dir, vf)
                # Load frame (may be grayscale 1-channel or 3-channel)
                img = Image.open(frame_path).convert('RGB')
                frame_images.append(transform(img))

            # Batch through InceptionV3
            v_tensors = torch.stack(frame_images).to(device)
            features = []
            with torch.no_grad():
                for i in range(0, len(v_tensors), batch_size):
                    batch = v_tensors[i:i + batch_size]
                    out = model(batch)
                    features.append(out.cpu().numpy())

            features = np.concatenate(features, axis=0)  # Shape: (num_frames, 2048)

            # Store in the pickle format expected by rnn_utils
            for feat in features:
                all_predictions.append([feat.tolist(), label, len(v_frames)])

    print(f"\nTotal frame representations extracted: {len(all_predictions)}")
    with open(output_pkl, 'wb') as fout:
        pickle.dump(all_predictions, fout)
    print(f"Features saved successfully to: {output_pkl}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract InceptionV3 GlobalPool features from video frames.")
    parser.add_argument('frames_folder', help="Path to folder containing gesture frames (train_frames or test_frames)")
    parser.add_argument('--output_pkl', default=None, help="Output pickle file name")
    parser.add_argument('--test', action='store_true', help="Whether this is the test dataset")
    parser.add_argument('--batch_size', type=int, default=32, help="Batch size for CNN inference")
    args = parser.parse_args()

    if args.output_pkl is None:
        if args.test or 'test' in args.frames_folder.lower():
            args.output_pkl = 'predicted-frames-GlobalPool-test.pkl'
        else:
            args.output_pkl = 'predicted-frames-GlobalPool-train.pkl'

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    extract_features(args.frames_folder, args.output_pkl, batch_size=args.batch_size, device=device)
