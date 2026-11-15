// Mirrors the response shapes returned by deployment/api/app.py's /predict endpoint.

export type Severity = "none" | "moderate" | "moderate_to_high" | "high";

// A citation the user can click through and verify -- url is null for
// sources that aren't individually linkable (e.g. the internal treatment DB).
export interface SourceRef {
  source: string;
  url: string | null;
}

export interface Treatment {
  crop: string;
  disease: string;
  pathogen_type: string;
  pathogen: string | null;
  symptoms: string[];
  treatment: string[];
  prevention: string[];
  severity: Severity;
}

export interface DirectResult {
  type: "DIRECT";
  crop: string;
  category: string;
  disease: string;
  confidence: number;
  treatment: Treatment;
  rag_used: false;
}

export interface RagEnhancedResult {
  type: "RAG_ENHANCED";
  crop: string;
  category: string;
  model_confidence: number;
  treatment: Treatment;
  rag_reasoning: string;
  rag_sources: SourceRef[];
  rag_latency_seconds: number;
  rag_used: true;
}

export interface RagPendingResult {
  type: "RAG_PENDING";
  crop: string;
  category: string;
  model_confidence: number;
  treatment: Treatment;
  message: string;
  rag_used: false;
}

export interface UncertainResult {
  type: "UNCERTAIN";
  stage: "crop_classification" | "disease_classification";
  crop: string;
  category?: string;
  confidence: number;
  message: string;
  rag_used?: false;
}

export interface AiFallbackResult {
  type: "AI_FALLBACK";
  plant: string;
  disease: string;
  is_healthy: boolean;
  vision_confidence: number | null;
  reasoning: string;
  sources: SourceRef[];
  rag_latency_seconds: number;
  message: string;
}

export type PredictResponse =
  | DirectResult
  | RagEnhancedResult
  | RagPendingResult
  | UncertainResult
  | AiFallbackResult;

export interface ScreeningReport {
  status: "PASSED" | "FLAGGED" | "REJECTED";
  security_checks: {
    magic_bytes_verified: boolean;
    payload_size_mb: number;
    decompression_bomb_guard: string;
    exif_metadata_stripped: boolean;
  };
  image_quality: {
    dimensions: string;
    megapixels: number;
    foliar_clarity_index: number;
    verdict: string;
  };
  domain_screening: {
    is_in_domain: boolean;
    free_energy_score: number;
    entropy_status: string;
    overfit_suspect: boolean;
  };
}

export interface DifferentialAlternative {
  condition: string;
  probability: number;
  status: string;
}

export interface DiagnosisReport {
  crop_taxonomy: {
    crop_name: string;
    botanical_family: string;
    in_14_crop_manifest: boolean;
  };
  disease_identification: {
    primary_disease: string;
    category_tag: string;
    pathogen_classification: string;
    severity_level: Severity;
  };
  calibration: {
    raw_model_confidence: number;
    calibrated_confidence: number;
    confidence_interval: string;
  };
  differential_diagnoses: DifferentialAlternative[];
  agent_validation: {
    botanical_critic_verdict: string;
    taxonomy_compatibility: string;
  };
}

export interface CureReport {
  action_urgency: "ROUTINE" | "HIGH PRIORITY" | "IMMEDIATE";
  organic_remedies: string[];
  chemical_treatments: string[];
  safety_and_ppe: {
    ppe_advisory: string;
    environmental_precaution: string;
  };
  prevention_roadmap: string[];
  verified_literature_sources: SourceRef[];
}

export interface FullPlantReport {
  report_id: string;
  session_id: string;
  summary: string;
  screening: ScreeningReport;
  diagnosis: DiagnosisReport;
  cure: CureReport;
  agent_audit_trail: Array<{
    agent: string;
    status: string;
    verdict: string;
  }>;
}

export interface HealthResponse {
  status: string;
  models_loaded: boolean;
  disease_crops_available: string[];
}
