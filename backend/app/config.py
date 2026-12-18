from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")

    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173"
    models_dir: Path = BASE_DIR / "models" / "weights"
    outputs_dir: Path = BASE_DIR / "outputs"
    max_upload_size_mb: int = 10

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def unet_checkpoint_path(self) -> Path:
        return Path(self.models_dir) / "unet_best.pth"

    @property
    def classifier_checkpoint_path(self) -> Path:
        return Path(self.models_dir) / "classifier_best.pth"

    @property
    def evaluation_metrics_path(self) -> Path:
        return Path(self.outputs_dir) / "evaluation" / "evaluation_metrics.json"

    @property
    def comparison_metrics_path(self) -> Path:
        return Path(self.outputs_dir) / "evaluation" / "comparison_metrics.json"

    @property
    def dataset_splits_path(self) -> Path:
        return Path(self.outputs_dir) / "dataset_splits_summary.json"


settings = Settings()
