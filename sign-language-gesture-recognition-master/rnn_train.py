"""
rnn_train.py
Given saved CNN features, train an LSTM RNN to model temporal sign language sequences.
Updated to modern PyTorch (Python 3.12 compatible, replaces deprecated tflearn).
"""
import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

from rnn_utils import get_data, load_labels, get_network_wide


def train(input_data_dump, model_file, label_file="retrained_labels.txt",
          batch_size=16, epochs=25, lr=0.001, auto_save=True):
    labels = load_labels(label_file)
    num_classes = len(labels)

    # Get data
    X_train, X_test, y_train, y_test = get_data(input_data_dump, labels=labels, ifTrain=True)

    if len(X_train) == 0:
        raise ValueError("No training sequences found in input data dump!")

    num_frames_per_video = X_train.shape[1]
    feature_dim = X_train.shape[2]

    print(f"\nTraining Config: {len(X_train)} train samples, {len(X_test)} val samples")
    print(f"Sequence length: {num_frames_per_video} frames, Feature size: {feature_dim}, Classes: {num_classes}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Build network
    model = get_network_wide(num_frames_per_video, feature_dim, num_classes).to(device)

    # Convert to PyTorch DataLoaders
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_dataset = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    os.makedirs('checkpoints', exist_ok=True)
    checkpoint_path = os.path.join('checkpoints', model_file)
    if not checkpoint_path.endswith('.pth') and not checkpoint_path.endswith('.model'):
        checkpoint_path += '.pth'

    best_val_acc = -1.0

    print("\n--- Starting Training ---")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == batch_y).sum().item()
            total += len(batch_y)

        train_loss = total_loss / total
        train_acc = 100.0 * correct / total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * len(batch_y)
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == batch_y).sum().item()
                val_total += len(batch_y)

        val_loss = val_loss / val_total if val_total > 0 else 0.0
        val_acc = 100.0 * val_correct / val_total if val_total > 0 else 0.0

        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Loss: {train_loss:.4f} | Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}%")

    if auto_save:
        torch.save({
            'model_state_dict': model.state_dict(),
            'num_classes': num_classes,
            'input_size': feature_dim,
            'num_frames': num_frames_per_video,
            'labels': labels
        }, checkpoint_path)
        print(f"\nModel saved successfully to: {checkpoint_path}")

    return checkpoint_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train an LSTM RNN for Gesture Recognition')
    parser.add_argument("input_file_dump", help="file containing intermediate representation of gestures from CNN")
    parser.add_argument("model_file", help="Name of model checkpoint file to save inside checkpoints folder")
    parser.add_argument("--label_file", default="retrained_labels.txt", help="path to label file")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--epochs", type=int, default=25, help="number of training epochs")
    parser.add_argument("--no_prompt", action="store_true", default=True, help="Automatically save model")
    args = parser.parse_args()

    train(args.input_file_dump, args.model_file, label_file=args.label_file,
          batch_size=args.batch_size, epochs=args.epochs, auto_save=True)
