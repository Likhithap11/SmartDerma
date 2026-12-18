from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch

from app.config import settings
from app.models.architectures import (
    DEFAULT_CLASS_ORDER,
    UNet,
    build_resnet50_classifier,
)


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if any(k.startswith("module.") for k in state_dict.keys()):
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    return state_dict


class ModelRegistry:
    """Singleton cache for U-Net and ResNet50 trained checkpoints."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._unet: Optional[UNet] = None
        self._classifier: Optional[torch.nn.Module] = None
        self._class_order: List[str] = list(DEFAULT_CLASS_ORDER)
        self._unet_error: Optional[str] = None
        self._classifier_error: Optional[str] = None

    def _extract_state_dict(self, checkpoint_obj) -> Tuple[Dict[str, torch.Tensor], dict]:
        if isinstance(checkpoint_obj, dict):
            for key in ("model_state_dict", "state_dict", "weights"):
                if key in checkpoint_obj and isinstance(checkpoint_obj[key], dict):
                    return _strip_module_prefix(checkpoint_obj[key]), checkpoint_obj
            if all(isinstance(v, torch.Tensor) for v in checkpoint_obj.values()):
                return _strip_module_prefix(checkpoint_obj), {}
        raise ValueError("Unsupported checkpoint format.")

    def _resolve_class_order(self, metadata: dict) -> List[str]:
        if "idx_to_class" in metadata and isinstance(metadata["idx_to_class"], dict):
            idx_map = {int(k): str(v).upper() for k, v in metadata["idx_to_class"].items()}
            return [idx_map[i] for i in sorted(idx_map.keys())]
        if "class_to_idx" in metadata and isinstance(metadata["class_to_idx"], dict):
            inv = {int(v): str(k).upper() for k, v in metadata["class_to_idx"].items()}
            return [inv[i] for i in sorted(inv.keys())]
        if "classes" in metadata and isinstance(metadata["classes"], (list, tuple)):
            return [str(c).upper() for c in metadata["classes"]]
        return list(DEFAULT_CLASS_ORDER)

    def get_unet(self) -> Optional[UNet]:
        if self._unet is not None:
            return self._unet

        ckpt_path = Path(settings.unet_checkpoint_path)
        if not ckpt_path.exists():
            self._unet_error = f"Checkpoint file not found at {ckpt_path}"
            return None

        try:
            raw = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            state_dict, _ = self._extract_state_dict(raw)
            model = UNet(in_channels=3, out_channels=1, base_features=64)
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
            self._unet = model
            self._unet_error = None
            return self._unet
        except Exception as exc:
            self._unet_error = f"Failed to load unet_best.pth: {exc}"
            return None

    def get_classifier(self) -> Optional[torch.nn.Module]:
        if self._classifier is not None:
            return self._classifier

        ckpt_path = Path(settings.classifier_checkpoint_path)
        if not ckpt_path.exists():
            self._classifier_error = f"Checkpoint file not found at {ckpt_path}"
            return None

        try:
            raw = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            state_dict, metadata = self._extract_state_dict(raw)
            self._class_order = self._resolve_class_order(metadata)
            num_classes = len(self._class_order)

            use_dropout = any(k.startswith("fc.1.") for k in state_dict.keys())
            model = build_resnet50_classifier(num_classes=num_classes, use_dropout=use_dropout)
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
            self._classifier = model
            self._classifier_error = None
            return self._classifier
        except Exception as exc:
            self._classifier_error = f"Failed to load classifier_best.pth: {exc}"
            return None

    @property
    def class_order(self) -> List[str]:
        return self._class_order

    def get_status(self) -> dict:
        unet = self.get_unet()
        clf = self.get_classifier()
        class_mapping = {str(idx): code for idx, code in enumerate(self._class_order)}

        return {
            "backend_online": True,
            "device": str(self.device),
            "unet": {
                "name": "U-Net Lesion Segmentation",
                "filename": "unet_best.pth",
                "available": unet is not None,
                "path": str(settings.unet_checkpoint_path),
                "device": str(self.device),
                "architecture": "UNet(in_channels=3, out_channels=1, base_features=64)",
                "class_mapping": None,
                "message": "Loaded and cached" if unet is not None else (self._unet_error or "Model not available"),
            },
            "classifier": {
                "name": "ResNet50 7-Class Classifier",
                "filename": "classifier_best.pth",
                "available": clf is not None,
                "path": str(settings.classifier_checkpoint_path),
                "device": str(self.device),
                "architecture": "ResNet50 (7-class transfer learning head)",
                "class_mapping": class_mapping if clf is not None else None,
                "message": "Loaded and cached" if clf is not None else (self._classifier_error or "Model not available"),
            },
            "ready_for_inference": (unet is not None) and (clf is not None),
        }

    def reset_cache(self) -> None:
        self._unet = None
        self._classifier = None


model_registry = ModelRegistry()
