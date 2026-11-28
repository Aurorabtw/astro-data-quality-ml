"""Model definitions: SVM / random forest on engineered features, small 1D CNN on time views."""

from __future__ import annotations

import random

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn


def make_svm(seed: int):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, gamma="scale", random_state=seed))


def make_random_forest(seed: int):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=1)


def sklearn_scores(model, X: np.ndarray) -> np.ndarray:
    """Continuous 'corruption' score (higher = more likely corrupted)."""

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


class LightCurveCNN(nn.Module):
    """Three conv blocks + global average pooling + linear head (2 input channels)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=9, padding=4), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cnn_scores(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    epochs: int = 40,
    batch_size: int = 32,
) -> nn.Module:
    """Train with Adam; keep the epoch with the best validation ROC AUC."""

    _set_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    model = LightCurveCNN()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))
    generator = torch.Generator().manual_seed(seed)

    best_auc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(Xt), generator=generator)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            if len(batch) < 2:
                continue
            optimiser.zero_grad()
            loss_fn(model(Xt[batch]), yt[batch]).backward()
            optimiser.step()
        auc = roc_auc_score(y_val, cnn_scores(model, X_val))
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model
