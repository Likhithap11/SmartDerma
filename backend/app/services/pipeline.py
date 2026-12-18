import base64
import io
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image
from torchvision import transforms

from app.models.architectures import ISIC_CATEGORIES
from app.models.loader import model_registry
from app.services.gradcam import ResNetGradCAM

MEDICAL_DISCLAIMER = (
    "SmartDerma is an experimental AI-assisted skin lesion analysis research prototype. "
    "It is not a clinically validated diagnostic system and is not a substitute for "
    "professional medical evaluation. Model scores and Grad-CAM heatmaps cannot confirm "
    "or rule out skin cancer or other diseases."
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SEG_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

CLF_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def encode_rgb_to_data_url(rgb_array: np.ndarray, fmt: str = "PNG") -> str:
    pil_img = Image.fromarray(rgb_array.astype(np.uint8))
    buffer = io.BytesIO()
    pil_img.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"


def build_segmentation_overlay(orig_rgb: np.ndarray, mask_binary: np.ndarray) -> np.ndarray:
    overlay = orig_rgb.copy()
    mask_bool = mask_binary > 0
    tint = np.zeros_like(orig_rgb, dtype=np.uint8)
    tint[:, :] = [14, 165, 233]
    blended = cv2.addWeighted(orig_rgb, 0.65, tint, 0.35, 0)
    overlay[mask_bool] = blended[mask_bool]

    contours, _ = cv2.findContours(mask_binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (15, 41, 66), thickness=2)
    return overlay


def build_lesion_focused_image(orig_rgb: np.ndarray, mask_binary: np.ndarray) -> Tuple[np.ndarray, float]:
    h, w = orig_rgb.shape[:2]
    total_pixels = float(h * w)
    lesion_pixels = float(np.sum(mask_binary > 0))
    coverage_pct = round((lesion_pixels / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0

    if coverage_pct < 0.5:
        return orig_rgb.copy(), coverage_pct

    ys, xs = np.where(mask_binary > 0)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())

    pad_y = int(0.12 * (y_max - y_min + 1))
    pad_x = int(0.12 * (x_max - x_min + 1))
    y0 = max(0, y_min - pad_y)
    y1 = min(h, y_max + pad_y + 1)
    x0 = max(0, x_min - pad_x)
    x1 = min(w, x_max + pad_x + 1)

    masked_full = orig_rgb.copy()
    bg_mask = mask_binary == 0
    masked_full[bg_mask] = (masked_full[bg_mask].astype(np.float32) * 0.20).astype(np.uint8)

    crop = masked_full[y0:y1, x0:x1]
    if crop.size == 0:
        return orig_rgb.copy(), coverage_pct
    return crop, coverage_pct


def generate_guidance_text(predicted_code: str) -> str:
    high_priority = {"MEL", "BCC", "AKIEC"}
    if predicted_code in high_priority:
        return (
            f"The experimental model assigned its highest score to {predicted_code} "
            f"({ISIC_CATEGORIES.get(predicted_code, predicted_code)}). Because this category is "
            "associated with clinically significant lesions in dermatology literature, prompt "
            "in-person examination by a board-certified dermatologist is strongly recommended. "
            "Do not rely on automated scores to delay clinical care."
        )
    return (
        f"The experimental model assigned its highest score to {predicted_code} "
        f"({ISIC_CATEGORIES.get(predicted_code, predicted_code)}). Automated model scores "
        "do not confirm benign status or rule out malignancy. Please consult a qualified "
        "dermatologist or healthcare provider for any changing, symptomatic, or uncertain skin lesion."
    )


def run_full_analysis(image: Image.Image) -> Dict:
    unet = model_registry.get_unet()
    classifier = model_registry.get_classifier()
    if unet is None or classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available. Required checkpoints (unet_best.pth and classifier_best.pth) are not loaded.",
        )

    start_time = time.perf_counter()
    device = model_registry.device
    orig_rgb = np.array(image, dtype=np.uint8)
    orig_h, orig_w = orig_rgb.shape[:2]

    seg_tensor = SEG_TRANSFORM(image).unsqueeze(0).to(device)
    with torch.no_grad():
        seg_logits = unet(seg_tensor)
        seg_probs = torch.sigmoid(seg_logits)[0, 0].cpu().numpy()

    mask_resized_prob = cv2.resize(seg_probs, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    mask_binary = (mask_resized_prob >= 0.5).astype(np.uint8) * 255

    seg_overlay = build_segmentation_overlay(orig_rgb, mask_binary)
    lesion_focused_rgb, coverage_pct = build_lesion_focused_image(orig_rgb, mask_binary)

    lesion_pil = Image.fromarray(lesion_focused_rgb)
    clf_input_pil = lesion_pil.resize((224, 224), Image.Resampling.BILINEAR)
    clf_input_rgb = np.array(clf_input_pil, dtype=np.uint8)
    clf_tensor = CLF_TRANSFORM(lesion_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = classifier(clf_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    class_order = model_registry.class_order
    scores: List[Dict] = []
    for idx, code in enumerate(class_order):
        scores.append(
            {
                "code": code,
                "name": ISIC_CATEGORIES.get(code, code),
                "score": round(float(probs[idx]), 6),
            }
        )

    sorted_scores = sorted(scores, key=lambda x: x["score"], reverse=True)
    top_pred = sorted_scores[0]
    pred_idx = class_order.index(top_pred["code"])

    gradcam = ResNetGradCAM(classifier)
    heatmap_rgb, gradcam_overlay_rgb, _ = gradcam.generate(
        input_tensor=clf_tensor,
        target_class_idx=pred_idx,
        base_rgb_uint8=clf_input_rgb,
        alpha=0.45,
    )

    elapsed = round(time.perf_counter() - start_time, 4)
    mask_rgb = np.stack([mask_binary, mask_binary, mask_binary], axis=-1)

    return {
        "success": True,
        "original_image": encode_rgb_to_data_url(orig_rgb),
        "segmentation_mask": encode_rgb_to_data_url(mask_rgb),
        "segmentation_overlay": encode_rgb_to_data_url(seg_overlay),
        "lesion_focused_image": encode_rgb_to_data_url(lesion_focused_rgb),
        "classifier_input_image": encode_rgb_to_data_url(clf_input_rgb),
        "predicted_category": top_pred["code"],
        "predicted_full_name": top_pred["name"],
        "class_probability_scores": sorted_scores,
        "top_three": sorted_scores[:3],
        "gradcam_heatmap": encode_rgb_to_data_url(heatmap_rgb),
        "gradcam_overlay": encode_rgb_to_data_url(gradcam_overlay_rgb),
        "inference_seconds": elapsed,
        "classification_input_mode": "Lesion-Focused (U-Net Predicted Mask)",
        "lesion_coverage_percent": coverage_pct,
        "image_width": orig_w,
        "image_height": orig_h,
        "screening_recommendation": generate_guidance_text(top_pred["code"]),
        "medical_disclaimer": MEDICAL_DISCLAIMER,
    }


def run_gradcam_only(
    image: Image.Image,
    target_category: Optional[str] = None,
    alpha: float = 0.45,
    use_segmentation: bool = True,
) -> Dict:
    classifier = model_registry.get_classifier()
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available. Required checkpoint classifier_best.pth is not loaded.",
        )

    start_time = time.perf_counter()
    device = model_registry.device
    orig_rgb = np.array(image, dtype=np.uint8)
    orig_h, orig_w = orig_rgb.shape[:2]

    classifier_source_pil = image
    if use_segmentation:
        unet = model_registry.get_unet()
        if unet is not None:
            seg_tensor = SEG_TRANSFORM(image).unsqueeze(0).to(device)
            with torch.no_grad():
                seg_probs = torch.sigmoid(unet(seg_tensor))[0, 0].cpu().numpy()
            mask_resized = cv2.resize(seg_probs, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            mask_binary = (mask_resized >= 0.5).astype(np.uint8) * 255
            focused_rgb, _ = build_lesion_focused_image(orig_rgb, mask_binary)
            classifier_source_pil = Image.fromarray(focused_rgb)

    clf_input_pil = classifier_source_pil.resize((224, 224), Image.Resampling.BILINEAR)
    clf_input_rgb = np.array(clf_input_pil, dtype=np.uint8)
    clf_tensor = CLF_TRANSFORM(classifier_source_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = classifier(clf_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    class_order = model_registry.class_order
    scores = [
        {
            "code": code,
            "name": ISIC_CATEGORIES.get(code, code),
            "score": round(float(probs[idx]), 6),
        }
        for idx, code in enumerate(class_order)
    ]
    sorted_scores = sorted(scores, key=lambda x: x["score"], reverse=True)
    predicted_code = sorted_scores[0]["code"]

    if target_category and target_category.upper() in class_order:
        explained_code = target_category.upper()
    else:
        explained_code = predicted_code

    explained_idx = class_order.index(explained_code)
    gradcam = ResNetGradCAM(classifier)
    heatmap_rgb, overlay_rgb, _ = gradcam.generate(
        input_tensor=clf_tensor,
        target_class_idx=explained_idx,
        base_rgb_uint8=clf_input_rgb,
        alpha=alpha,
    )

    elapsed = round(time.perf_counter() - start_time, 4)

    return {
        "success": True,
        "classifier_input_image": encode_rgb_to_data_url(clf_input_rgb),
        "gradcam_heatmap": encode_rgb_to_data_url(heatmap_rgb),
        "gradcam_overlay": encode_rgb_to_data_url(overlay_rgb),
        "predicted_category": predicted_code,
        "predicted_full_name": ISIC_CATEGORIES.get(predicted_code, predicted_code),
        "explained_category": explained_code,
        "explained_full_name": ISIC_CATEGORIES.get(explained_code, explained_code),
        "class_probability_scores": sorted_scores,
        "inference_seconds": elapsed,
        "medical_disclaimer": MEDICAL_DISCLAIMER,
        "explanation_note": (
            "Highlighted Grad-CAM regions indicate image areas that most strongly influenced "
            f"the ResNet50 score for '{explained_code}'. Visual salience demonstrates model "
            "feature attribution only and does not establish clinical correctness."
        ),
    }
