import sys
from pathlib import Path

BACKEND_PATH = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_PATH) not in sys.path:
    sys.path.insert(0, str(BACKEND_PATH))

from app.models.architectures import (  # noqa: E402, F401
    DEFAULT_CLASS_ORDER,
    ISIC_CATEGORIES,
    UNet,
    build_resnet50_classifier,
)
