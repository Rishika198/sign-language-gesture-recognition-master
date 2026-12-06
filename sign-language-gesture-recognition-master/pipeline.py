"""
pipeline.py
Automated end-to-end execution of the Sign Language Gesture Recognition pipeline:
  1. Data Extraction from lsa64_cut.zip -> train_videos & test_videos
  2. Hand Segmentation & Frame Extraction -> train_frames & test_frames
  3. CNN Spatial Feature Extraction (InceptionV3) -> .pkl files
  4. RNN Temporal Modeling (LSTM) -> checkpoints/pool.pth
  5. Evaluation & Metrics -> result.txt & accuracy report
"""
import os
import sys
import time
import argparse

from prepare_data import prepare_dataset
from video_to_frame import convert as extract_frames_func
from extract_features import extract_features
from rnn_train import train as train_rnn_func
from rnn_eval import evaluate as eval_rnn_func


def run_pipeline(zip_path='lsa64_cut.zip',
                 classes=('Accept', 'Appear', 'Argentina', 'Away'),
                 train_per_class=8,
                 test_per_class=2,
                 max_frames=30,
                 epochs=25,
                 batch_size=16,
                 model_file='pool.pth'):
    t_start = time.time()
    print("=" * 60)
    print(" SIGN LANGUAGE GESTURE RECOGNITION: END-TO-END PIPELINE")
    print("=" * 60)
    print(f"Target classes: {list(classes)}")
    print(f"Videos per class: {train_per_class} train, {test_per_class} test")
    print(f"Frames per video: {max_frames}")
    print(f"Training epochs: {epochs}, Batch size: {batch_size}")
    print("=" * 60)

    # 1. Dataset Preparation
    print("\n[STEP 1/5] Extracting video dataset...")
    prepare_dataset(zip_path=zip_path,
                    train_dir='train_videos',
                    test_dir='test_videos',
                    target_classes=classes,
                    train_per_class=train_per_class,
                    test_per_class=test_per_class)

    # 2. Frame Extraction & Hand Segmentation
    print("\n[STEP 2/5] Extracting frames and applying hand segmentation...")
    print("  -> Processing train videos...")
    extract_frames_func('train_videos', 'train_frames', max_frames=max_frames)
    print("  -> Processing test videos...")
    extract_frames_func('test_videos', 'test_frames', max_frames=max_frames)

    # 3. Spatial Feature Extraction (InceptionV3)
    print("\n[STEP 3/5] Extracting InceptionV3 CNN spatial features...")
    train_pkl = 'predicted-frames-GlobalPool-train.pkl'
    test_pkl = 'predicted-frames-GlobalPool-test.pkl'
    print("  -> Extracting train features...")
    extract_features('train_frames', train_pkl, batch_size=32)
    print("  -> Extracting test features...")
    extract_features('test_frames', test_pkl, batch_size=32)

    # 4. Train the LSTM RNN
    print("\n[STEP 4/5] Training LSTM RNN temporal model...")
    checkpoint_path = train_rnn_func(
        input_data_dump=train_pkl,
        model_file=model_file,
        label_file='retrained_labels.txt',
        batch_size=batch_size,
        epochs=epochs,
        auto_save=True
    )

    # 5. Evaluate on Test Videos
    print("\n[STEP 5/5] Evaluating on test set...")
    acc, Y, preds = eval_rnn_func(
        input_data_dump=test_pkl,
        model_file=model_file,
        label_file='retrained_labels.txt',
        batch_size=batch_size
    )

    t_total = time.time() - t_start
    print("\n" + "=" * 60)
    print(f" PIPELINE COMPLETED SUCCESSFULLY IN {t_total:.1f} SECONDS!")
    print(f" Final Test Accuracy: {acc:.2f}%")
    print(f" Checkpoint: {checkpoint_path}")
    print(f" Predictions file: result.txt")
    print("=" * 60)
    return acc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run end-to-end Sign Language Gesture Recognition pipeline.")
    parser.add_argument('--zip_path', default='lsa64_cut.zip', help="Path to lsa64_cut.zip")
    parser.add_argument('--classes', nargs='+', default=['Accept', 'Appear', 'Argentina', 'Away'],
                        help="Gesture classes to include")
    parser.add_argument('--train_count', type=int, default=8, help="Train videos per class")
    parser.add_argument('--test_count', type=int, default=2, help="Test videos per class")
    parser.add_argument('--frames', type=int, default=30, help="Frames sampled per video")
    parser.add_argument('--epochs', type=int, default=25, help="LSTM training epochs")
    parser.add_argument('--batch_size', type=int, default=16, help="Batch size")
    args = parser.parse_args()

    run_pipeline(
        zip_path=args.zip_path,
        classes=args.classes,
        train_per_class=args.train_count,
        test_per_class=args.test_count,
        max_frames=args.frames,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
