import uuid
import io
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from loguru import logger

from app.models.schemas import JobStatusResponse, JobStatus, EvaluationReport
from app.utils.image_utils import load_image_from_bytes, resize_if_needed
from app.config import settings

router = APIRouter()

# In-memory job store for Phase 1
# Phase 2 (Java backend + PostgreSQL) will take over persistence
_jobs: dict[str, dict] = {}


async def run_evaluation_pipeline(job_id: str, image_bytes: bytes):
    """
    Full 6-stage pipeline. Runs as a FastAPI background task.
    Imports are inside the function to avoid circular imports and allow lazy loading.
    """
    _jobs[job_id]["status"] = JobStatus.PROCESSING

    try:
        from PIL import Image
        from app.services.detector import DetectorService
        from app.services.ocr_service import extract_text
        from app.services.contrast import evaluate_contrast
        from app.services.heuristics import run_all_rules
        from app.services.vlm import analyze_with_vlm
        from app.services.report import generate_report

        # Stage 1 — Load & preprocess
        image = load_image_from_bytes(image_bytes)
        image = resize_if_needed(image, settings.max_image_dimension)
        img_w, img_h = image.size
        logger.info(f"[{job_id}] Stage 1 complete — image {img_w}x{img_h}px")

        # Stage 2 — Component detection
        detector = DetectorService()
        elements = detector.detect(image)
        logger.info(f"[{job_id}] Stage 2 complete — {len(elements)} elements detected")

        # Stage 3 — OCR + contrast
        text_elements = extract_text(image)
        contrast_results = evaluate_contrast(image, text_elements)
        logger.info(
            f"[{job_id}] Stage 3 complete — {len(text_elements)} text elements, "
            f"{sum(1 for r in contrast_results if not r.passes_wcag)} contrast failures"
        )

        # Stage 4 — Heuristic rules
        findings = run_all_rules(elements, text_elements, contrast_results, img_w, img_h)
        logger.info(f"[{job_id}] Stage 4 complete — {len(findings)} findings")

        # Stage 5 — VLM holistic analysis
        vlm_analysis = analyze_with_vlm(image, findings)
        logger.info(
            f"[{job_id}] Stage 5 complete — VLM overall score: "
            f"{(vlm_analysis.visual_hierarchy_score + vlm_analysis.cognitive_load_score) / 2:.1f}/10"
        )

        # Stage 6 — Report generation
        report = generate_report(
            job_id=job_id,
            image_width=img_w,
            image_height=img_h,
            elements=elements,
            text_elements=text_elements,
            contrast_results=contrast_results,
            findings=findings,
            vlm=vlm_analysis,
        )
        logger.info(f"[{job_id}] Stage 6 complete — score: {report.accessibility_score.overall}/100")

        _jobs[job_id]["status"] = JobStatus.COMPLETE
        _jobs[job_id]["report"] = report

    except Exception as e:
        logger.error(f"[{job_id}] Pipeline failed: {e}")
        _jobs[job_id]["status"] = JobStatus.FAILED
        _jobs[job_id]["error"] = str(e)


@router.post("/evaluate", response_model=JobStatusResponse, status_code=202)
async def submit_evaluation(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """Accept a screenshot upload and kick off the evaluation pipeline asynchronously."""
    # Validate file type
    if file.content_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Upload PNG, JPEG, or WebP.",
        )

    # Validate file size
    image_bytes = await file.read()
    size_mb = len(image_bytes) / (1024 * 1024)
    if size_mb > settings.max_image_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {size_mb:.1f}MB. Maximum allowed: {settings.max_image_size_mb}MB.",
        )

    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": JobStatus.PENDING, "report": None, "error": None}

    background_tasks.add_task(run_evaluation_pipeline, job_id, image_bytes)
    logger.info(f"Evaluation job {job_id} queued for '{file.filename}'")

    return JobStatusResponse(job_id=job_id, status=JobStatus.PENDING)


@router.get("/evaluate/{job_id}", response_model=JobStatusResponse)
async def get_evaluation_status(job_id: str):
    """Poll for the result of a submitted evaluation job."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    job = _jobs[job_id]
    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        report=job.get("report"),
        error=job.get("error"),
    )
