import random
from typing import Tuple
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF

from ml.config import IMAGENET_MEAN, IMAGENET_STD


class ISICSegmentationDataset(Dataset):
    """Dataset with synchronized geometric augmentations for image & binary mask."""

    def __init__(self, csv_path: str, split: str, image_size: int = 256) -> None:
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.split = split
        self.image_size = image_size
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        mask = Image.open(row["mask_path"]).convert("L")

        image = TF.resize(image, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.NEAREST)

        if self.split == "train":
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            angle = random.uniform(-20.0, 20.0)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
            image = transforms.ColorJitter(brightness=0.15, contrast=0.15)(image)

        img_tensor = self.normalize(TF.to_tensor(image))
        mask_np = (np.array(mask, dtype=np.float32) > 127.5).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)
        return img_tensor, mask_tensor


class ISICClassificationDataset(Dataset):
    """Dataset with training-only augmentations for 7-class dermoscopy classification."""

    def __init__(self, csv_path: str, split: str, image_size: int = 224) -> None:
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.split = split

        if split == "train":
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomRotation(degrees=25),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        return self.transform(image), int(row["label_idx"])
