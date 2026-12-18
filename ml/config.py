from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models" / "weights"
OUTPUTS_DIR = ROOT_DIR / "outputs"
EVAL_DIR = OUTPUTS_DIR / "evaluation"

TASK1_IMG_DIR = DATA_DIR / "isic2018_task1" / "ISIC2018_Task1-2_Training_Input"
TASK1_MASK_DIR = DATA_DIR / "isic2018_task1" / "ISIC2018_Task1_Training_GroundTruth"

TASK3_IMG_DIR = DATA_DIR / "isic2018_task3" / "ISIC2018_Task3_Training_Input"
TASK3_CSV_PATH = (
    DATA_DIR / "isic2018_task3" / "ISIC2018_Task3_Training_GroundTruth" / "ISIC2018_Task3_Training_GroundTruth.csv"
)
HAM10000_METADATA_CSV = DATA_DIR / "isic2018_task3" / "HAM10000_metadata.csv"

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEED = 42
