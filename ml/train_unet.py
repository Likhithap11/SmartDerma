"""Train U-Net on ISIC 2018 Task 1 with BCE + Soft Dice Loss and Early Stopping."""
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.architectures import UNet
from ml.config import MODELS_DIR, OUTPUTS_DIR, SEED
from ml.datasets import ISICSegmentationDataset


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        smooth = 1e-6
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice.mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


def compute_batch_dice(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = (torch.sigmoid(logits) >= 0.5).float()
    intersection = (preds * targets).sum(dim=(2, 3))
    union = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
    return float(dice.mean().item())


def train_unet(epochs: int = 30, batch_size: int = 16, lr: float = 1e-4, patience: int = 7) -> None:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = OUTPUTS_DIR / "splits" / "segmentation_splits.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Split file missing: {csv_path}. Run python -m ml.prepare_datasets first.")

    train_ds = ISICSegmentationDataset(str(csv_path), split="train", image_size=256)
    val_ds = ISICSegmentationDataset(str(csv_path), split="val", image_size=256)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = UNet(in_channels=3, out_channels=1, base_features=64).to(device)
    criterion = BCEDiceLoss(bce_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_val_dice = -1.0
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in tqdm(train_loader, desc=f"U-Net Epoch {epoch}/{epochs} [Train]"):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                loss = criterion(logits, masks)
                val_loss += loss.item() * imgs.size(0)
                val_dice += compute_batch_dice(logits, masks) * imgs.size(0)
        val_loss /= len(val_ds)
        val_dice /= len(val_ds)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_dice={val_dice:.4f}")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_dice": val_dice})

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_dice": best_val_dice,
                },
                MODELS_DIR / "unet_best.pth",
            )
            print(f"Saved improved unet_best.pth (val_dice={best_val_dice:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    hist_dir = OUTPUTS_DIR / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    with open(hist_dir / "unet_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    train_unet()
