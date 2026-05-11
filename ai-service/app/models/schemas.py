from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class Severity(str, Enum):
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"


class BoundingBox(BaseModel):
    x: float = Field(..., description="Left edge, normalized 0-1")
    y: float = Field(..., description="Top edge, normalized 0-1")
    width: float = Field(..., description="Width, normalized 0-1")
    height: float = Field(..., description="Height, normalized 0-1")
    x_px: int = Field(..., description="Left edge in pixels")
    y_px: int = Field(..., description="Top edge in pixels")
    width_px: int = Field(..., description="Width in pixels")
    height_px: int = Field(..., description="Height in pixels")


class DetectedElement(BaseModel):
    element_id: str
    label: str
    confidence: float
    bbox: BoundingBox


class TextElement(BaseModel):
    element_id: str
    text: str
    bbox: BoundingBox
    estimated_font_size_px: float
    is_heading: bool


class ContrastResult(BaseModel):
    element_id: str
    text: str
    foreground_hex: str
    background_hex: str
    contrast_ratio: float
    required_ratio: float
    passes_wcag: bool
    wcag_level: str


class HeuristicFinding(BaseModel):
    finding_id: str
    rule_id: str
    rule_name: str
    severity: Severity
    affected_element_ids: list[str]
    description: str
    evidence: str
    recommendation: str


class VLMAnalysis(BaseModel):
    visual_hierarchy_score: int = Field(..., ge=0, le=10)
    cognitive_load_score: int = Field(..., ge=0, le=10)
    alignment_score: int = Field(..., ge=0, le=10)
    whitespace_score: int = Field(..., ge=0, le=10)
    overall_assessment: str
    specific_issues: list[str]
    strengths: list[str]


class AccessibilityScore(BaseModel):
    overall: int = Field(..., ge=0, le=100)
    contrast_compliance: int
    element_sizing: int
    visual_hierarchy: int
    cognitive_load: int
    heuristic_compliance: int


class CodeFix(BaseModel):
    element_description: str
    issue: str
    css_snippet: str


class EvaluationReport(BaseModel):
    job_id: str
    executive_summary: str
    accessibility_score: AccessibilityScore
    detected_elements: list[DetectedElement]
    text_elements: list[TextElement]
    contrast_results: list[ContrastResult]
    heuristic_findings: list[HeuristicFinding]
    vlm_analysis: VLMAnalysis
    code_fixes: list[CodeFix]
    image_width_px: int
    image_height_px: int


class EvaluationRequest(BaseModel):
    job_id: str


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETE = "complete"
    FAILED = "failed"


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    report: Optional[EvaluationReport] = None
    error: Optional[str] = None
