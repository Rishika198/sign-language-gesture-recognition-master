"""
rnn_model.py
PyTorch implementation of the Wide LSTM Architecture for temporal gesture recognition.
Matches the 256-unit LSTM + Dropout (0.2) + Fully Connected Softmax architecture from the paper.
"""
import torch
import torch.nn as nn


class SignLanguageLSTM(nn.Module):
    def __init__(self, input_size=2048, hidden_size=256, num_classes=4, dropout=0.2):
        super(SignLanguageLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size)
        lstm_out, _ = self.lstm(x)
        # Take output of last frame in the sequence
        last_frame_out = lstm_out[:, -1, :]
        dropped = self.dropout(last_frame_out)
        logits = self.fc(dropped)
        return logits
