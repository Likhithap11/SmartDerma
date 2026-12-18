"""
Dataset extraction, integrity verification, duplicate detection,
image-mask pairing, and lesion-group-aware train/val/test splitting.
"""
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from tqdm import tqdm

from ml.config import (
    CLASS_NAMES,
    HAM10000_METADATA_CSV,
    OUTPUTS_DIR,
    SEED,
    TASK1_IMG_DIR,
    TASK1_MASK_DIR,
    TASK3_CSV_PATH,
    TASK3_IMG_DIR,
)


def extract_zip_if_needed(zip_path: Path, target_dir: Path) -> None:
    if zip_path.exists() and not target_dir.exists():
        print(f"Extracting {zip_path} -> {target_dir} ...")
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)


def verify_image_and_hash(img_path: Path) -> Tuple[bool, Optional[str]]:
    try:
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            im.load()
        h = hashlib.md5(img_path.read_bytes()).hexdigest()
        return True, h
    except (UnidentifiedImageError, OSError, SyntaxError):
        return False, None


def prepare_segmentation_splits() -> Optional[Dict]:
    if not TASK1_IMG_DIR.exists() or not TASK1_MASK_DIR.exists():
        print("Task 1 directories not found. Skipping segmentation split preparation.")
        return None

    records = []
    seen_hashes = set()
    corrupted = 0
    duplicates = 0
    missing_masks = 0

    image_files = sorted([p for p in TASK1_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    for img_path in tqdm(image_files, desc="Verifying Task 1 images & masks"):
        stem = img_path.stem
        mask_path = TASK1_MASK_DIR / f"{stem}_segmentation.png"
        if not mask_path.exists():
            missing_masks += 1
            continue

        ok_img, img_hash = verify_image_and_hash(img_path)
        ok_mask, _ = verify_image_and_hash(mask_path)
        if not (ok_img and ok_mask):
            corrupted += 1
            continue

        if img_hash in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(img_hash)

        records.append(
            {
                "image_id": stem,
                "image_path": str(img_path.resolve()),
                "mask_path": str(mask_path.resolve()),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return None

    df_shuffled = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n = len(df_shuffled)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    df_shuffled["split"] = "test"
    df_shuffled.loc[: n_train - 1, "split"] = "train"
    df_shuffled.loc[n_train : n_train + n_val - 1, "split"] = "val"

    splits_dir = OUTPUTS_DIR / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    df_shuffled.to_csv(splits_dir / "segmentation_splits.csv", index=False)

    return {
        "total_valid_pairs": int(n),
        "corrupted_skipped": corrupted,
        "duplicates_removed": duplicates,
        "missing_masks": missing_masks,
        "train": int((df_shuffled["split"] == "train").sum()),
        "val": int((df_shuffled["split"] == "val").sum()),
        "test": int((df_shuffled["split"] == "test").sum()),
    }


def prepare_classification_splits() -> Optional[Dict]:
    if not TASK3_IMG_DIR.exists() or not TASK3_CSV_PATH.exists():
        print("Task 3 directories/CSV not found. Skipping classification split preparation.")
        return None

    gt_df = pd.read_csv(TASK3_CSV_PATH)
    lesion_lookup: Dict[str, str] = {}
    if HAM10000_METADATA_CSV.exists():
        meta_df = pd.read_csv(HAM10000_METADATA_CSV)
        if {"image_id", "lesion_id"}.issubset(meta_df.columns):
            lesion_lookup = dict(zip(meta_df["image_id"], meta_df["lesion_id"]))

    records: List[Dict] = []
    seen_hashes = set()
    corrupted = 0
    duplicates = 0
    missing_images = 0

    for _, row in tqdm(gt_df.iterrows(), total=len(gt_df), desc="Verifying Task 3 images & labels"):
        image_id = str(row["image"]).strip()
        img_path = TASK3_IMG_DIR / f"{image_id}.jpg"
        if not img_path.exists():
            img_path = TASK3_IMG_DIR / f"{image_id}.png"
        if not img_path.exists():
            missing_images += 1
            continue

        ok, img_hash = verify_image_and_hash(img_path)
        if not ok:
            corrupted += 1
            continue

        if img_hash in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(img_hash)

        label_idx = None
        label_name = None
        for idx, cname in enumerate(CLASS_NAMES):
            if float(row[cname]) == 1.0:
                label_idx = idx
                label_name = cname
                break
        if label_idx is None:
            continue

        records.append(
            {
                "image_id": image_id,
                "lesion_id": lesion_lookup.get(image_id, image_id),
                "image_path": str(img_path.resolve()),
                "label": label_name,
                "label_idx": label_idx,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return None

    has_groups = df["lesion_id"].nunique() < len(df)
    if has_groups:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = list(sgkf.split(df, df["label_idx"], df["lesion_id"]))
        _, test_idx = folds[0]
        df["split"] = "train"
        df.loc[test_idx, "split"] = "test"
        val_mask = folds[1][1]
        df.loc[val_mask, "split"] = "val"
    else:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
        _, temp_idx = next(sss1.split(df, df["label_idx"]))
        temp_df = df.iloc[temp_idx]
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
        val_rel, test_rel = next(sss2.split(temp_df, temp_df["label_idx"]))
        df["split"] = "train"
        df.loc[temp_df.index[val_rel], "split"] = "val"
        df.loc[temp_df.index[test_rel], "split"] = "test"

    splits_dir = OUTPUTS_DIR / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(splits_dir / "classification_splits.csv", index=False)

    per_class = df["label"].value_counts().to_dict()
    return {
        "total_valid_images": int(len(df)),
        "lesion_group_aware": bool(has_groups),
        "unique_lesions": int(df["lesion_id"].nunique()),
        "corrupted_skipped": corrupted,
        "duplicates_removed": duplicates,
        "missing_images": missing_images,
        "train": int((df["split"] == "train").sum()),
        "val": int((df["split"] == "val").sum()),
        "test": int((df["split"] == "test").sum()),
        "class_distribution": {k: int(per_class.get(k, 0)) for k in CLASS_NAMES},
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    seg_summary = prepare_segmentation_splits()
    clf_summary = prepare_classification_splits()

    summary = {
        "segmentation": seg_summary,
        "classification": clf_summary,
    }
    out_file = OUTPUTS_DIR / "dataset_splits_summary.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved split summary to {out_file}")


if __name__ == "__main__":
    main()
