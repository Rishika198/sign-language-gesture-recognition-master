"""
video_to_frame.py
Extracts frames from gesture videos, applies hand segmentation, and saves processed frames.
"""
import cv2
import os
import argparse
from tqdm import tqdm
import handsegment as hs


def convert(gesture_folder, target_folder, max_frames=30, resize_dim=(299, 299)):
    gesture_folder = os.path.abspath(gesture_folder)
    target_folder = os.path.abspath(target_folder)
    os.makedirs(target_folder, exist_ok=True)

    gestures = [g for g in os.listdir(gesture_folder) if os.path.isdir(os.path.join(gesture_folder, g))]

    print(f"Source Directory containing gestures: {gesture_folder}")
    print(f"Destination Directory containing frames: {target_folder}")
    print(f"Frames per video: {max_frames}")

    for gesture in tqdm(gestures, desc="Gestures", unit='gesture', ascii=True):
        gesture_path = os.path.join(gesture_folder, gesture)
        gesture_frames_path = os.path.join(target_folder, gesture)
        os.makedirs(gesture_frames_path, exist_ok=True)

        videos = [v for v in os.listdir(gesture_path) if v.endswith(('.mp4', '.avi', '.mov'))]

        for video in tqdm(videos, desc=f"Videos in {gesture}", unit='video', leave=False, ascii=True):
            video_path = os.path.join(gesture_path, video)
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if total_frames <= 0:
                cap.release()
                continue

            video_base = os.path.splitext(video)[0]
            read_frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                read_frames.append(frame)
            cap.release()

            if not read_frames:
                continue

            # Sample exactly max_frames indices across the video duration
            if len(read_frames) >= max_frames:
                step = len(read_frames) / float(max_frames)
                indices = [int(i * step) for i in range(max_frames)]
            else:
                # Pad by repeating the last frame
                indices = list(range(len(read_frames)))
                while len(indices) < max_frames:
                    indices.append(len(read_frames) - 1)

            last_seg = None
            for count, idx in enumerate(indices):
                frame_filename = f"{video_base}_frame_{count:03d}.jpeg"
                frame_out_path = os.path.join(gesture_frames_path, frame_filename)

                if os.path.exists(frame_out_path):
                    continue

                raw_frame = read_frames[idx]
                # Apply hand segmentation
                segmented = hs.handsegment(raw_frame)
                gray = cv2.cvtColor(segmented, cv2.COLOR_BGR2GRAY)
                # Resize for consistency and faster I/O
                if resize_dim:
                    gray = cv2.resize(gray, resize_dim)

                cv2.imwrite(frame_out_path, gray)

    print("Frame extraction complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract Individual Frames from gesture videos with Hand Segmentation.')
    parser.add_argument('gesture_folder', help='Path to folder containing folders of videos of different gestures.')
    parser.add_argument('target_folder', help='Path to folder where extracted frames should be kept.')
    parser.add_argument('--max_frames', type=int, default=30, help='Number of frames to extract per video (default: 30)')
    args = parser.parse_args()

    convert(args.gesture_folder, args.target_folder, max_frames=args.max_frames)
