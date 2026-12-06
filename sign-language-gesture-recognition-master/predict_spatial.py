"""
predict_spatial.py
Extracts spatial CNN features from gesture frames using InceptionV3.
Updated to work with modern PyTorch / Python 3.12 while preserving README CLI compatibility.
"""
import argparse
import os
from extract_features import extract_features
import torch


def main():
    parser = argparse.ArgumentParser(description="Predict spatial features on frames using InceptionV3.")
    parser.add_argument("graph", nargs='?', default="retrained_graph.pb", help="graph/model to be executed (or dummy)")
    parser.add_argument("frames_folder", help="Path to folder containing folders of frames of different gestures.")
    parser.add_argument("--input_layer", default="input", help="name of input layer")
    parser.add_argument("--output_layer", default="module_apply_default/InceptionV3/Logits/GlobalPool",
                        help="name of output layer")
    parser.add_argument("--test", action="store_true", help="passed if frames_folder belongs to test_data")
    parser.add_argument("--batch_size", "--batch", dest="batch_size", type=int, default=32, help="batch size")
    args = parser.parse_args()

    is_test = args.test or 'test' in args.frames_folder.lower()
    output_pkl = 'predicted-frames-GlobalPool-test.pkl' if is_test else 'predicted-frames-GlobalPool-train.pkl'

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Extracting features from {args.frames_folder} -> {output_pkl} using InceptionV3 ({device})...")
    extract_features(args.frames_folder, output_pkl, batch_size=args.batch_size, device=device)


if __name__ == '__main__':
    main()
