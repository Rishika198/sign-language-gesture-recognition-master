"""
rnn_eval.py
Evaluate a test set of video representations through the trained LSTM RNN model.
Outputs predictions vs gold labels to result.txt and prints accuracy report.
"""
import argparse
import os
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from rnn_utils import get_data, load_labels
from rnn_model import SignLanguageLSTM


def evaluate(input_data_dump, model_file, label_file="retrained_labels.txt", batch_size=16):
    labels = load_labels(label_file)
    num_classes = len(labels)
    rev_labels = {v: k for k, v in labels.items()}

    # Load test data
    X, Y = get_data(input_data_dump, labels=labels, ifTrain=False)

    if len(X) == 0:
        raise ValueError("No test sequences found in input data dump!")

    num_frames_per_video = X.shape[1]
    feature_dim = X.shape[2]

    # Resolve model file path
    checkpoint_path = os.path.join('checkpoints', model_file)
    if not os.path.exists(checkpoint_path) and os.path.exists(checkpoint_path + '.pth'):
        checkpoint_path += '.pth'

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {checkpoint_path}")

    print(f"\nLoading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    model = SignLanguageLSTM(input_size=feature_dim, hidden_size=256,
                             num_classes=num_classes, dropout=0.2)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    with torch.no_grad():
        x_tensor = torch.from_numpy(X).to(device)
        logits = model(x_tensor)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    # Write predictions to result.txt (matching README specification)
    results_path = "result.txt"
    with open(results_path, "w") as f:
        f.write("gold, pred\n")
        for gold, pred in zip(Y, preds):
            f.write(f"{rev_labels.get(gold, str(gold))} {rev_labels.get(pred, str(pred))}\n")
    print(f"Predictions and gold labels saved to: {results_path}")

    # Accuracy calculation
    accuracy = 100.0 * np.sum(preds == Y) / len(Y)
    print("\n" + "=" * 45)
    print(f"  Test Evaluation Accuracy: {accuracy:.2f}% ({np.sum(preds == Y)}/{len(Y)})")
    print("=" * 45)

    # Detailed metrics
    target_names = [rev_labels[i].capitalize() for i in range(num_classes)]
    try:
        report = classification_report(Y, preds, target_names=target_names, zero_division=0)
        print("\nClassification Report:\n", report)
    except Exception as e:
        print("Note on report:", e)

    return accuracy, Y, preds


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test the trained Sign Language RNN model')
    parser.add_argument("input_file_dump", help="file containing intermediate representation of gestures")
    parser.add_argument("model_file", help="Name of the model file to evaluate")
    parser.add_argument("--label_file", default="retrained_labels.txt", help="path to label file")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    args = parser.parse_args()

    evaluate(args.input_file_dump, args.model_file, label_file=args.label_file, batch_size=args.batch_size)
