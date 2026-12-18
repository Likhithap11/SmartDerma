"""
Evaluate trained U-Net and ResNet50 checkpoints on held-out test splits,
generate confusion matrix, ROC curves, per-class CSV report, and run paired
comparative analysis (Original Image vs Lesion-Focused Image classification).
"""
import json
import sys
import time
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

BACKEND_PATH = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_PATH) not in sys.path:
    sys.path.insert(0, str(BACKEND_PATH))

from app.models.loader import model_registry  # noqa: E402
from app.services.pipeline import build_lesion_focused_image  # noqa: E402
from ml.config import EVAL_DIR, IMAGENET_MEAN, IMAGENET_STD, OUTPUTS_DIR  # noqa: E402
from ml.datasets import ISICSegmentationDataset  # noqa: E402


def evaluate_segmentation(device: torch.device) -> dict:
    unet = model_registry.get_unet()
    seg_csv = OUTPUTS_DIR / "splits" / "segmentation_splits.csv"
    if unet is None or not seg_csv.exists():
        return {"available": False}

    ds = ISICSegmentationDataset(str(seg_csv), split="test", image_size=256)
    loader = DataLoader(ds, batch_size=16, shuffle=False)

    dices, ious, precs, recalls, times = [], [], [], [], []
    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc="Evaluating U-Net"):
            imgs, masks = imgs.to(device), masks.to(device)
            t0 = time.perf_counter()
            logits = unet(imgs)
            times.append((time.perf_counter() - t0) / imgs.size(0))

            preds = (torch.sigmoid(logits) >= 0.5).float()
            tp = (preds * masks).sum(dim=(2, 3))
            fp = (preds * (1 - masks)).sum(dim=(2, 3))
            fn = ((1 - preds) * masks).sum(dim=(2, 3))

            dice = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
            iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
            prec = (tp + 1e-6) / (tp + fp + 1e-6)
            rec = (tp + 1e-6) / (tp + fn + 1e-6)

            dices.extend(dice.squeeze(1).cpu().tolist())
            ious.extend(iou.squeeze(1).cpu().tolist())
            precs.extend(prec.squeeze(1).cpu().tolist())
            recalls.extend(rec.squeeze(1).cpu().tolist())

    return {
        "available": True,
        "test_samples": len(ds),
        "dice_coefficient": round(float(np.mean(dices)), 4),
        "iou": round(float(np.mean(ious)), 4),
        "precision": round(float(np.mean(precs)), 4),
        "recall": round(float(np.mean(recalls)), 4),
        "avg_inference_seconds": round(float(np.mean(times)), 4),
    }


def evaluate_classification_and_comparison(device: torch.device) -> tuple:
    clf = model_registry.get_classifier()
    unet = model_registry.get_unet()
    clf_csv = OUTPUTS_DIR / "splits" / "classification_splits.csv"
    if clf is None or not clf_csv.exists():
        return {"available": False}, None

    df = pd.read_csv(clf_csv)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    class_names = model_registry.class_order

    seg_tf = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    clf_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    y_true = []
    y_pred_orig, y_prob_orig, orig_times = [], [], []
    y_pred_focus, y_prob_focus, focus_times, coverages = [], [], [], []
    paired_samples = []
    misclassified = []

    with torch.no_grad():
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Evaluating Classifier (Paired)"):
            pil_img = Image.open(row["image_path"]).convert("RGB")
            orig_rgb = np.array(pil_img, dtype=np.uint8)
            h, w = orig_rgb.shape[:2]
            true_idx = int(row["label_idx"])
            y_true.append(true_idx)

            t0 = time.perf_counter()
            in_orig = clf_tf(pil_img).unsqueeze(0).to(device)
            probs_a = torch.softmax(clf(in_orig), dim=1)[0].cpu().numpy()
            orig_times.append(time.perf_counter() - t0)
            pred_a = int(np.argmax(probs_a))
            y_pred_orig.append(pred_a)
            y_prob_orig.append(probs_a)

            if unet is not None:
                t1 = time.perf_counter()
                seg_in = seg_tf(pil_img).unsqueeze(0).to(device)
                seg_prob = torch.sigmoid(unet(seg_in))[0, 0].cpu().numpy()
                mask_bin = (cv2.resize(seg_prob, (w, h)) >= 0.5).astype(np.uint8) * 255
                focused_rgb, cov = build_lesion_focused_image(orig_rgb, mask_bin)
                in_focus = clf_tf(Image.fromarray(focused_rgb)).unsqueeze(0).to(device)
                probs_b = torch.softmax(clf(in_focus), dim=1)[0].cpu().numpy()
                focus_times.append(time.perf_counter() - t1)
                pred_b = int(np.argmax(probs_b))
                y_pred_focus.append(pred_b)
                y_prob_focus.append(probs_b)
                coverages.append(cov)

                if len(paired_samples) < 8:
                    paired_samples.append(
                        {
                            "image_id": row["image_id"],
                            "true_label": class_names[true_idx],
                            "original_pred": class_names[pred_a],
                            "lesion_focused_pred": class_names[pred_b],
                            "lesion_coverage_percent": cov,
                        }
                    )

                if pred_b != true_idx and len(misclassified) < 12:
                    misclassified.append(
                        {
                            "image_id": row["image_id"],
                            "true_label": class_names[true_idx],
                            "predicted_label": class_names[pred_b],
                            "top_score": round(float(probs_b[pred_b]), 4),
                        }
                    )

    active_preds = y_pred_focus if y_pred_focus else y_pred_orig
    active_probs = np.array(y_prob_focus if y_prob_focus else y_prob_orig)

    acc = float(accuracy_score(y_true, active_preds))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, active_preds, average="macro", zero_division=0
    )
    try:
        roc_auc = float(roc_auc_score(y_true, active_probs, multi_class="ovr", average="macro"))
    except ValueError:
        roc_auc = None

    report_dict = classification_report(
        y_true, active_preds, target_names=class_names, output_dict=True, zero_division=0
    )
    pd.DataFrame(report_dict).transpose().to_csv(EVAL_DIR / "classification_report.csv")

    cm = confusion_matrix(y_true, active_preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("SmartDerma Confusion Matrix")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    y_true_bin = np.eye(len(class_names))[y_true]
    fig, ax = plt.subplots(figsize=(7, 6))
    roc_data = {}
    for idx, cname in enumerate(class_names):
        if y_true_bin[:, idx].sum() > 0:
            fpr, tpr, _ = roc_curve(y_true_bin[:, idx], active_probs[:, idx])
            auc_val = float(roc_auc_score(y_true_bin[:, idx], active_probs[:, idx]))
            ax.plot(fpr, tpr, label=f"{cname} (AUC={auc_val:.3f})")
            roc_data[cname] = round(auc_val, 4)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    clf_metrics = {
        "available": True,
        "test_samples": len(test_df),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "macro_roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "per_class_auc": roc_data,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "per_class_report": {
            k: v for k, v in report_dict.items() if k in class_names
        },
        "misclassified_samples": misclassified,
        "avg_inference_seconds": round(float(np.mean(focus_times if focus_times else orig_times)), 4),
    }

    comparison = None
    if y_pred_focus:
        acc_a = float(accuracy_score(y_true, y_pred_orig))
        pa, ra, f1_a, _ = precision_recall_fscore_support(y_true, y_pred_orig, average="macro", zero_division=0)
        try:
            auc_a = float(roc_auc_score(y_true, np.array(y_prob_orig), multi_class="ovr", average="macro"))
        except ValueError:
            auc_a = None

        comparison = {
            "test_samples": len(test_df),
            "original_image_classification": {
                "accuracy": round(acc_a, 4),
                "macro_precision": round(float(pa), 4),
                "macro_recall": round(float(ra), 4),
                "macro_f1": round(float(f1_a), 4),
                "roc_auc": round(auc_a, 4) if auc_a is not None else None,
                "avg_inference_seconds": round(float(np.mean(orig_times)), 4),
            },
            "lesion_focused_classification": {
                "accuracy": round(acc, 4),
                "macro_precision": round(float(p_macro), 4),
                "macro_recall": round(float(r_macro), 4),
                "macro_f1": round(float(f1_macro), 4),
                "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
                "avg_inference_seconds": round(float(np.mean(focus_times)), 4),
                "avg_lesion_coverage_percent": round(float(np.mean(coverages)), 2),
            },
            "paired_samples": paired_samples,
        }

    return clf_metrics, comparison


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    device = model_registry.device
    seg_metrics = evaluate_segmentation(device)
    clf_metrics, comparison = evaluate_classification_and_comparison(device)

    history = {}
    for name in ("unet_history.json", "classifier_history.json"):
        p = OUTPUTS_DIR / "history" / name
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                history[name.replace("_history.json", "")] = json.load(f)

    eval_payload = {
        "segmentation": seg_metrics,
        "classification": clf_metrics,
        "training_history": history,
    }
    with open(EVAL_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    if comparison is not None:
        with open(EVAL_DIR / "comparison_metrics.json", "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2)

    print(f"Evaluation artifacts saved in {EVAL_DIR}")


if __name__ == "__main__":
    main()
