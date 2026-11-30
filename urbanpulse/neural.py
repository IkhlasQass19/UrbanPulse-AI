"""Small supervised CPU PyTorch models. Recurrent models consume true within-equipment sequences."""
from __future__ import annotations

import numpy as np

from .torch_runtime import nn, torch


class Network(nn.Module):
    def __init__(self, kind, inputs, outputs):
        super().__init__()
        self.sequence = kind in {"LSTM", "GRU"}
        if self.sequence:
            recurrent = nn.LSTM if kind == "LSTM" else nn.GRU
            self.encoder = recurrent(inputs, 24, batch_first=True)
        else:
            self.encoder = nn.Sequential(nn.Linear(inputs, 32), nn.ReLU(), nn.Linear(32, 24), nn.ReLU())
        self.head = nn.Linear(24, outputs)

    def forward(self, x):
        if self.sequence:
            seq, _ = self.encoder(x)
            return self.head(seq[:, -1])
        return self.head(self.encoder(x))


class TorchPredictor:
    def __init__(self, name, task, epochs, seed):
        self.name, self.task, self.epochs, self.seed = name, task, epochs, seed

    def fit(self, x, y):
        torch.set_num_threads(1)
        # Independent seed stream used by sample order.
        torch.manual_seed(self.seed)
        order_rng = np.random.default_rng(self.seed)
        labels = y.reshape(len(y), -1)
        self.model = Network(self.name, x.shape[-1], labels.shape[-1])
        self.location = labels.mean(axis=0)
        self.spread = labels.std(axis=0).clip(min=1e-6)
        if self.task == "failure":
            positives = labels.sum()
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - positives) / positives))
        else:
            labels = (labels - self.location) / self.spread
            loss_fn = nn.SmoothL1Loss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=.004)
        self.model.train()
        for _ in range(self.epochs):
            order = order_rng.permutation(len(x))
            for offset in range(0, len(x), 128):
                idx = order[offset:offset + 128]
                optimizer.zero_grad()
                loss = loss_fn(self.model(torch.from_numpy(x[idx])), torch.from_numpy(labels[idx]).float())
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 2.)
                optimizer.step()
        return self

    def predict(self, x):
        self.model.eval()
        with torch.inference_mode():
            batches = [self.model(torch.from_numpy(x[i:i+256])) for i in range(0, len(x), 256)]
            out = torch.cat(batches)
            if self.task == "failure":
                return torch.sigmoid(out).numpy().ravel()
            values = out.numpy() * self.spread + self.location
            return values.ravel() if self.task == "rul" else values
