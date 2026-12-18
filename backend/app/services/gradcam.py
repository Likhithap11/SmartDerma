from typing import Tuple
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class ResNetGradCAM:
    """Grad-CAM for ResNet50 targeting the final bottleneck block (layer4[-1])."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = model.layer4[-1]

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: int,
        base_rgb_uint8: np.ndarray,
        alpha: float = 0.45,
    ) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
        activations = []
        gradients = []

        def forward_hook(_module, _inp, out):
            activations.append(out.detach())

        def backward_hook(_module, _grad_in, grad_out):
            gradients.append(grad_out[0].detach())

        fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self.model(input_tensor)
                score = logits[0, target_class_idx]
                score.backward()

            if not activations or not gradients:
                raise RuntimeError("Grad-CAM failed to capture feature maps or gradients.")

            fmap = activations[0][0]
            grad = gradients[0][0]

            weights = grad.mean(dim=(1, 2))
            cam = torch.sum(weights.view(-1, 1, 1) * fmap, dim=0)
            cam = F.relu(cam)

            cam_np = cam.cpu().numpy()
            max_val = float(cam_np.max())
            if max_val > 1e-8:
                cam_np = (cam_np - float(cam_np.min())) / (max_val - float(cam_np.min()) + 1e-8)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            h, w = base_rgb_uint8.shape[:2]
            cam_resized = cv2.resize(cam_np.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            cam_resized = np.clip(cam_resized, 0.0, 1.0)

            heatmap_uint8 = np.uint8(255 * cam_resized)
            heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

            alpha = float(np.clip(alpha, 0.05, 0.95))
            overlay_rgb = cv2.addWeighted(base_rgb_uint8, 1.0 - alpha, heatmap_rgb, alpha, 0)

            return heatmap_rgb, overlay_rgb, logits.detach()
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.zero_grad(set_to_none=True)
