"""Downstream melanoma classifier (EfficientNet-B0) for bias & fairness evaluation (FR9 / FR10)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class LesionDataset(Dataset):
    """Image dataset reading paths and binary labels from a DataFrame."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].astype(np.float32).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float]:
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, self.labels[idx]


def get_transforms(img_size: int = 224):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_efficientnet_b0(pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)
    return model


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for x, _ in loader:
        logits = model(x.to(device)).squeeze(-1)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def train_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 42,
    device: torch.device | None = None,
) -> Tuple[nn.Module, dict]:
    """Train EfficientNet-B0 binary classifier and keep best validation ROC-AUC weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf, eval_tf = get_transforms(224)
    train_loader = DataLoader(LesionDataset(train_df, train_tf), batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(LesionDataset(val_df, eval_tf), batch_size=batch_size, shuffle=False, num_workers=2)

    n_pos = int((train_df["label"] == 1).sum())
    n_neg = int((train_df["label"] == 0).sum())
    pos_weight = torch.tensor([max(n_neg / max(n_pos, 1), 0.1)], dtype=torch.float32, device=device)

    model = build_efficientnet_b0(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = -1.0
    best_state = None
    history = []

    val_y = val_df["label"].to_numpy(dtype=int)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = torch.as_tensor(y, dtype=torch.float32, device=device)
            optimizer.zero_grad()
            loss = criterion(model(x).squeeze(-1), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
        scheduler.step()

        val_probs = predict_probs(model, val_loader, device)
        val_auc = float(roc_auc_score(val_y, val_probs))
        avg_loss = total_loss / max(len(train_df), 1)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_auc": round(val_auc, 4)})
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_val_auc": round(best_auc, 4), "history": history}
