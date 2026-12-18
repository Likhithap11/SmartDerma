"""Train ResNet50 on ISIC 2018 Task 3 with class-weighted CrossEntropyLoss and Early Stopping."""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

from ml.architectures import build_resnet50_classifier
from ml.config import CLASS_NAMES, MODELS_DIR, OUTPUTS_DIR, SEED
from ml.datasets import ISICClassificationDataset


def compute_class_weights(csv_path: str) -> torch.Tensor:
    df = pd.read_csv(csv_path)
    train_df = df[df["split"] == "train"]
    counts = np.array([(train_df["label_idx"] == i).sum() for i in range(len(CLASS_NAMES))], dtype=np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(CLASS_NAMES) * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def train_classifier(epochs: int = 25, batch_size: int = 32, lr: float = 1e-4, patience: int = 6) -> None:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = OUTPUTS_DIR / "splits" / "classification_splits.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Split file missing: {csv_path}. Run python -m ml.prepare_datasets first.")

    train_ds = ISICClassificationDataset(str(csv_path), split="train", image_size=224)
    val_ds = ISICClassificationDataset(str(csv_path), split="val", image_size=224)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    pretrained = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model = build_resnet50_classifier(num_classes=len(CLASS_NAMES), use_dropout=True)
    pretrained_dict = {k: v for k, v in pretrained.state_dict().items() if not k.startswith("fc.")}
    model.load_state_dict(pretrained_dict, strict=False)
    model.to(device)

    class_weights = compute_class_weights(str(csv_path)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        for imgs, labels in tqdm(train_loader, desc=f"ResNet50 Epoch {epoch}/{epochs} [Train]"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
        train_loss /= len(train_ds)
        train_acc = train_correct / len(train_ds)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                loss = criterion(logits, labels)
                val_loss += loss.item() * imgs.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
        val_loss /= len(val_ds)
        val_acc = val_correct / len(val_ds)

        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
            }
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_accuracy": best_val_acc,
                    "classes": CLASS_NAMES,
                    "class_to_idx": {c: i for i, c in enumerate(CLASS_NAMES)},
                },
                MODELS_DIR / "classifier_best.pth",
            )
            print(f"Saved improved classifier_best.pth (val_acc={best_val_acc:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    hist_dir = OUTPUTS_DIR / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    with open(hist_dir / "classifier_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    train_classifier()
