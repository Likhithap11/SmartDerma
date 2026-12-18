from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class ClassScore(BaseModel):
    code: str
    name: str
    score: float


class ModelCheckpointStatus(BaseModel):
    name: str
    filename: str
    available: bool
    path: str
    device: str
    architecture: str
    class_mapping: Optional[Dict[str, str]] = None
    message: str


class ModelsStatusResponse(BaseModel):
    backend_online: bool
    device: str
    unet: ModelCheckpointStatus
    classifier: ModelCheckpointStatus
    ready_for_inference: bool


class HealthResponse(BaseModel):
    status: str
    service: str
    ready_for_inference: bool
    device: str


class AnalyzeResponse(BaseModel):
    success: bool
    original_image: str
    segmentation_mask: str
    segmentation_overlay: str
    lesion_focused_image: str
    classifier_input_image: str
    predicted_category: str
    predicted_full_name: str
    class_probability_scores: List[ClassScore]
    top_three: List[ClassScore]
    gradcam_heatmap: str
    gradcam_overlay: str
    inference_seconds: float
    classification_input_mode: str
    lesion_coverage_percent: float
    image_width: int
    image_height: int
    screening_recommendation: str
    medical_disclaimer: str


class GradCAMResponse(BaseModel):
    success: bool
    classifier_input_image: str
    gradcam_heatmap: str
    gradcam_overlay: str
    predicted_category: str
    predicted_full_name: str
    explained_category: str
    explained_full_name: str
    class_probability_scores: List[ClassScore]
    inference_seconds: float
    medical_disclaimer: str
    explanation_note: str


class DatasetStatisticsResponse(BaseModel):
    success: bool
    official_source_url: str
    isic_task1_official_count: int
    isic_task3_official_count: int
    published_ham10000_distribution: List[Dict[str, Any]]
    local_splits_available: bool
    local_splits: Optional[Dict[str, Any]] = None
    note: str


class MetricsResponse(BaseModel):
    available: bool
    message: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    artifacts: List[str] = []


class ComparisonResponse(BaseModel):
    available: bool
    message: Optional[str] = None
    comparison: Optional[Dict[str, Any]] = None
