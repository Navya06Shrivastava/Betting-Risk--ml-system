"""
LSTM-based detectors for session addiction and temporal loss chasing.
Includes supervised multi-label classifier and unsupervised autoencoder variant.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional


class LSTMMultiLabelClassifier(nn.Module):
    """
    Multi-label LSTM for detecting: [chase, spike, arb, addiction]
    Input: sequence of N bets, each represented as a feature vector.
    """

    def __init__(self, input_dim: int = 7, hidden1: int = 128, hidden2: int = 64, n_labels: int = 4):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden1, batch_first=True)
        self.dropout1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.dropout2 = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden2, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, n_labels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, (h_n, _) = self.lstm2(out)
        out = self.dropout2(h_n.squeeze(0))  # last hidden state
        out = self.relu(self.fc1(out))
        return self.sigmoid(self.fc2(out))


class LSTMAutoencoder(nn.Module):
    """
    Unsupervised LSTM autoencoder for session anomaly detection.
    High reconstruction error = anomalous session behaviour.
    """

    def __init__(self, input_dim: int = 7, latent_dim: int = 32, seq_len: int = 50):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim

        # Encoder
        self.enc_lstm1 = nn.LSTM(input_dim, 128, batch_first=True)
        self.enc_lstm2 = nn.LSTM(128, latent_dim, batch_first=True)

        # Decoder
        self.repeat = seq_len  # for RepeatVector equivalent
        self.dec_lstm1 = nn.LSTM(latent_dim, 32, batch_first=True)
        self.dec_lstm2 = nn.LSTM(32, 128, batch_first=True)
        self.output_layer = nn.Linear(128, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode
        out, _ = self.enc_lstm1(x)
        _, (h_n, _) = self.enc_lstm2(out)
        latent = h_n.squeeze(0)  # (batch, latent_dim)

        # Decode — repeat latent across time steps
        repeated = latent.unsqueeze(1).repeat(1, self.seq_len, 1)
        out, _ = self.dec_lstm1(repeated)
        out, _ = self.dec_lstm2(out)
        return self.output_layer(out)  # (batch, seq_len, input_dim)


class LSTMTrainer:
    """Training loop for both LSTM variants."""

    def __init__(self, model: nn.Module, lr: float = 1e-3, weight_decay: float = 1e-4):
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def train_classifier(
        self, X: np.ndarray, y: np.ndarray, epochs: int = 50, batch_size: int = 256, patience: int = 5
    ) -> list[float]:
        """Train multi-label classifier with early stopping on validation AUCPR."""
        from sklearn.metrics import average_precision_score

        # 80/20 split
        split = int(0.8 * len(X))
        train_ds = TensorDataset(torch.FloatTensor(X[:split]), torch.FloatTensor(y[:split]))
        val_X, val_y = torch.FloatTensor(X[split:]).to(self.device), y[split:]
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        criterion = nn.BCELoss()
        best_score, wait = 0.0, 0
        history = []

        for epoch in range(epochs):
            self.model.train()
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                preds = self.model(batch_X)
                loss = criterion(preds, batch_y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_preds = self.model(val_X).cpu().numpy()
            score = float(np.mean([
                average_precision_score(val_y[:, i], val_preds[:, i])
                for i in range(val_y.shape[1])
            ]))
            history.append(score)

            if score > best_score:
                best_score = score
                wait = 0
                torch.save(self.model.state_dict(), "best_lstm_classifier.pt")
            else:
                wait += 1
                if wait >= patience:
                    break

        self.model.load_state_dict(torch.load("best_lstm_classifier.pt"))
        return history

    def train_autoencoder(
        self, X_normal: np.ndarray, epochs: int = 100, batch_size: int = 256
    ) -> tuple[list[float], float]:
        """Train autoencoder on normal sessions. Returns losses and anomaly threshold."""
        train_ds = TensorDataset(torch.FloatTensor(X_normal))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        criterion = nn.MSELoss()
        losses = []

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            for (batch_X,) in train_loader:
                batch_X = batch_X.to(self.device)
                reconstructed = self.model(batch_X)
                loss = criterion(reconstructed, batch_X)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
            losses.append(epoch_loss / len(train_loader))

        # Compute anomaly threshold at 95th percentile
        self.model.eval()
        with torch.no_grad():
            all_X = torch.FloatTensor(X_normal).to(self.device)
            recon = self.model(all_X)
            errors = torch.mean((all_X - recon) ** 2, dim=(1, 2)).cpu().numpy()
        threshold = float(np.percentile(errors, 95))

        return losses, threshold
