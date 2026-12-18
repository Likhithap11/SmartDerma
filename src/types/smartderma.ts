export type PageId =
  | "home"
  | "analyze"
  | "explainable"
  | "models"
  | "dataset"
  | "performance"
  | "comparison"
  | "about";

export interface ClassScore {
  code: string;
  name: string;
  score: number;
}

export interface CheckpointStatus {
  name: string;
  filename: string;
  available: boolean;
  path: string;
  device: string;
  architecture: string;
  class_mapping?: Record<string, string> | null;
  message: string;
}

export interface ModelsStatusResponse {
  backend_online: boolean;
  device: string;
  unet: CheckpointStatus;
  classifier: CheckpointStatus;
  ready_for_inference: boolean;
}

export interface AnalyzeResponse {
  success: boolean;
  original_image: string;
  segmentation_mask: string;
  segmentation_overlay: string;
  lesion_focused_image: string;
  classifier_input_image: string;
  predicted_category: string;
  predicted_full_name: string;
  class_probability_scores: ClassScore[];
  top_three: ClassScore[];
  gradcam_heatmap: string;
  gradcam_overlay: string;
  inference_seconds: number;
  classification_input_mode: string;
  lesion_coverage_percent: number;
  image_width: number;
  image_height: number;
  screening_recommendation: string;
  medical_disclaimer: string;
}

export interface GradCAMResponse {
  success: boolean;
  classifier_input_image: string;
  gradcam_heatmap: string;
  gradcam_overlay: string;
  predicted_category: string;
  predicted_full_name: string;
  explained_category: string;
  explained_full_name: string;
  class_probability_scores: ClassScore[];
  inference_seconds: number;
  medical_disclaimer: string;
  explanation_note: string;
}

export interface DatasetStatisticsResponse {
  success: boolean;
  official_source_url: string;
  isic_task1_official_count: number;
  isic_task3_official_count: number;
  published_ham10000_distribution: { code: string; name: string; count: number }[];
  local_splits_available: boolean;
  local_splits?: {
    segmentation?: Record<string, unknown> | null;
    classification?: Record<string, unknown> | null;
  } | null;
  note: string;
}

export interface MetricsResponse {
  available: boolean;
  message?: string;
  metrics?: {
    segmentation?: Record<string, unknown>;
    classification?: Record<string, unknown>;
    training_history?: Record<string, Array<Record<string, number>>>;
  } | null;
  artifacts: string[];
}

export interface ComparisonResponse {
  available: boolean;
  message?: string;
  comparison?: {
    test_samples: number;
    original_image_classification: Record<string, number | null>;
    lesion_focused_classification: Record<string, number | null>;
    paired_samples: Array<{
      image_id: string;
      true_label: string;
      original_pred: string;
      lesion_focused_pred: string;
      lesion_coverage_percent: number;
    }>;
  } | null;
}

export const ISIC_CATEGORIES: { code: string; name: string }[] = [
  { code: "MEL", name: "Melanoma" },
  { code: "NV", name: "Melanocytic Nevus" },
  { code: "BCC", name: "Basal Cell Carcinoma" },
  { code: "AKIEC", name: "Actinic Keratosis / Intraepithelial Carcinoma" },
  { code: "BKL", name: "Benign Keratosis" },
  { code: "DF", name: "Dermatofibroma" },
  { code: "VASC", name: "Vascular Lesion" },
];

export const MEDICAL_DISCLAIMER_TEXT =
  "SmartDerma is an experimental AI-assisted skin lesion analysis research prototype. It is not a clinically validated diagnostic system and is not a substitute for professional medical evaluation. Model scores and Grad-CAM heatmaps cannot confirm or rule out skin cancer or other diseases.";
