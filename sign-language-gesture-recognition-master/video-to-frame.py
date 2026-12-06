"""
video-to-frame.py
Wrapper for video_to_frame.py matching the command-line interface in README.md.
"""
import sys
import argparse
from video_to_frame import convert

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract Individual Frames from gesture videos.')
    parser.add_argument('gesture_folder', help='Path to folder containing folders of videos of different gestures.')
    parser.add_argument('target_folder', help='Path to folder where extracted frames should be kept.')
    parser.add_argument('--max_frames', type=int, default=30, help='Max frames per video (default 30)')
    args = parser.parse_args()

    convert(args.gesture_folder, args.target_folder, max_frames=args.max_frames)
