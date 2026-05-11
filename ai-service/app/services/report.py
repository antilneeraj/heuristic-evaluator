import json
from loguru import logger
import google.generativeai as genai

from app.config import settings
from app.models.schemas import (
    DetectedElement,
    TextElement,
    ContrastResult,
    HeuristicFinding,
    VLMAnalysis,
    AccessibilityScore,
    CodeFix,
    EvaluationReport,
    Severity,
)

genai.configure(api_key=settings.gemini_api_key)
REPORT_MODEL = "gemini-1.5-flash"


def compute_accessibility_score(
    contrast_results: list[ContrastResult],
    elements: list[DetectedElement],
    findings: list[HeuristicFinding],
    vlm: VLMAnalysis,
) -> AccessibilityScore:
    """
    Compute weighted accessibility score (0-100).

    Weights:
    - Contrast compliance: 35%
    - Element sizing: 20%
    - Heuristic compliance: 25%
    - VLM visual quality: 20%
    """
    # Contrast compliance (0-100)
    if contrast_results:
        pass_count = sum(1 for r in contrast_results if r.passes_wcag)
        contrast_score = int((pass_count / len(contrast_results)) * 100)
    else:
        contrast_score = 100

    # Element sizing (0-100)
    from app.services.detector import INTERACTIVE_LABELS, MIN_INTERACTIVE_SIZE_PX

    interactive = [e for e in elements if e.label in INTERACTIVE_LABELS]
    if interactive:
        sized_ok = sum(
            1
            for e in interactive
            if e.bbox.width_px >= MIN_INTERACTIVE_SIZE_PX and e.bbox.height_px >= MIN_INTERACTIVE_SIZE_PX
        )
        sizing_score = int((sized_ok / len(interactive)) * 100)
    else:
        sizing_score = 100

    # Heuristic compliance (0-100)
    critical_count = sum(1 for f in findings if f.severity == Severity.CRITICAL)
    warning_count = sum(1 for f in findings if f.severity == Severity.WARNING)
    penalty = (critical_count * 15) + (warning_count * 7)
    heuristic_score = max(0, 100 - penalty)

    # VLM visual quality (0-100): average of 4 VLM scores scaled to 100
    vlm_avg = (
        vlm.visual_hierarchy_score
        + vlm.cognitive_load_score
        + vlm.alignment_score
        + vlm.whitespace_score
    ) / 4
    vlm_score = int(vlm_avg * 10)

    # Weighted overall
    overall = int(
        contrast_score * 0.35 + sizing_score * 0.20 + heuristic_score * 0.25 + vlm_score * 0.20
    )

    return AccessibilityScore(
        overall=overall,
        contrast_compliance=contrast_score,
        element_sizing=sizing_score,
        visual_hierarchy=int(vlm.visual_hierarchy_score * 10),
        cognitive_load=int(vlm.cognitive_load_score * 10),
        heuristic_compliance=heuristic_score,
    )


REPORT_PROMPT_TEMPLATE = """You are an expert UX/accessibility consultant. Based on the analysis data below, generate a structured evaluation report.

## Analysis Data

### Accessibility Score: {overall_score}/100

### Contrast Failures ({contrast_fails} issues):
{contrast_summary}

### Heuristic Findings ({finding_count} issues):
{findings_summary}

### VLM Holistic Assessment:
{vlm_summary}

## Your Task

Generate a JSON response with these exact fields:
{{
  "executive_summary": "<3-4 sentence plain English summary of the overall design quality and top priorities>",
  "code_fixes": [
    {{
      "element_description": "<what element this fix is for>",
      "issue": "<what the problem is>",
      "css_snippet": "<ready-to-use CSS snippet that fixes the issue>"
    }}
  ]
}}

Rules:
- executive_summary must be friendly, direct, and actionable — written for a developer, not an academic
- Provide CSS fixes for all contrast failures and sizing issues where possible
- CSS snippets must be valid CSS, not pseudocode
- Respond ONLY with valid JSON, no markdown fences"""


def generate_report(
    job_id: str,
    image_width: int,
    image_height: int,
    elements: list[DetectedElement],
    text_elements: list[TextElement],
    contrast_results: list[ContrastResult],
    findings: list[HeuristicFinding],
    vlm: VLMAnalysis,
) -> EvaluationReport:
    """Assemble final EvaluationReport."""

    score = compute_accessibility_score(contrast_results, elements, findings, vlm)

    # Build prompt context
    contrast_fails = [r for r in contrast_results if not r.passes_wcag]
    contrast_summary = (
        "\n".join(
            f"- '{r.text[:30]}': {r.foreground_hex} on {r.background_hex} = {r.contrast_ratio}:1 (need {r.required_ratio}:1)"
            for r in contrast_fails[:10]
        )
        or "No contrast failures detected."
    )

    findings_summary = (
        "\n".join(f"- [{f.severity.upper()}] {f.rule_name}: {f.description}" for f in findings[:10])
        or "No heuristic issues found."
    )

    vlm_summary = (
        f"Overall: {vlm.overall_assessment}\n"
        f"Issues: {', '.join(vlm.specific_issues[:5])}\n"
        f"Strengths: {', '.join(vlm.strengths[:3])}"
    )

    prompt = REPORT_PROMPT_TEMPLATE.format(
        overall_score=score.overall,
        contrast_fails=len(contrast_fails),
        contrast_summary=contrast_summary,
        finding_count=len(findings),
        findings_summary=findings_summary,
        vlm_summary=vlm_summary,
    )

    executive_summary = "Evaluation complete. See findings for details."
    code_fixes: list[CodeFix] = []

    try:
        model = genai.GenerativeModel(REPORT_MODEL)
        response = model.generate_content(prompt)
        raw = response.text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
        executive_summary = data.get("executive_summary", executive_summary)
        for fix in data.get("code_fixes", []):
            code_fixes.append(CodeFix(**fix))
    except Exception as e:
        logger.error(f"Report generation error: {e}")

    return EvaluationReport(
        job_id=job_id,
        executive_summary=executive_summary,
        accessibility_score=score,
        detected_elements=elements,
        text_elements=text_elements,
        contrast_results=contrast_results,
        heuristic_findings=findings,
        vlm_analysis=vlm,
        code_fixes=code_fixes,
        image_width_px=image_width,
        image_height_px=image_height,
    )
