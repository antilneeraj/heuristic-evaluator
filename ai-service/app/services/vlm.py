import json
from PIL import Image
import google.generativeai as genai
from loguru import logger

from app.config import settings
from app.models.schemas import VLMAnalysis, HeuristicFinding
from app.utils.image_utils import image_to_base64

genai.configure(api_key=settings.gemini_api_key)

VLM_MODEL = "gemini-1.5-flash"

VLM_SYSTEM_PROMPT = """You are a professional UX designer and accessibility expert performing a heuristic evaluation of a user interface screenshot.

You will receive:
1. A screenshot of a UI
2. A JSON summary of findings already detected by automated tools (element detection, contrast failures, sizing issues)

Your job is to evaluate the HOLISTIC visual design qualities that automated tools cannot measure:
- Visual hierarchy: Is there a clear primary → secondary → tertiary content flow?
- Cognitive load: Is the screen overwhelming or clean and focused?
- Alignment: Are elements consistently aligned? Is there an underlying grid?
- Whitespace: Is whitespace used well to separate and group content?
- Gestalt principles: Are related elements visually grouped? Is there clear proximity grouping?

Respond ONLY with a valid JSON object in this exact format (no markdown, no explanation, just JSON):
{
  "visual_hierarchy_score": <integer 0-10>,
  "cognitive_load_score": <integer 0-10, where 10 = low load = good>,
  "alignment_score": <integer 0-10>,
  "whitespace_score": <integer 0-10>,
  "overall_assessment": "<2-3 sentence plain English summary of the design quality>",
  "specific_issues": ["<issue 1>", "<issue 2>", ...],
  "strengths": ["<strength 1>", "<strength 2>", ...]
}

Be specific and actionable. Mention actual things you see in the image."""


def analyze_with_vlm(image: Image.Image, existing_findings: list[HeuristicFinding]) -> VLMAnalysis:
    """
    Send the screenshot to Gemini Vision for holistic layout analysis.
    Returns a VLMAnalysis with qualitative scores and feedback.
    """
    model = genai.GenerativeModel(VLM_MODEL)

    # Summarize existing findings to give VLM context
    findings_summary = [
        {
            "rule": f.rule_name,
            "severity": f.severity,
            "description": f.description,
        }
        for f in existing_findings
    ]

    user_prompt = f"""Please evaluate this UI screenshot holistically.

Automated tool findings already detected:
{json.dumps(findings_summary, indent=2)}

Now evaluate the visual design qualities (hierarchy, cognitive load, alignment, whitespace, Gestalt) that these automated tools cannot measure. Be specific about what you see."""

    img_base64 = image_to_base64(image)

    try:
        response = model.generate_content(
            [
                VLM_SYSTEM_PROMPT,
                {"mime_type": "image/png", "data": img_base64},
                user_prompt,
            ]
        )

        raw_text = response.text.strip()
        # Strip markdown fences if present
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]

        data = json.loads(raw_text)
        return VLMAnalysis(**data)

    except json.JSONDecodeError as e:
        logger.error(f"VLM returned invalid JSON: {e}")
        return VLMAnalysis(
            visual_hierarchy_score=5,
            cognitive_load_score=5,
            alignment_score=5,
            whitespace_score=5,
            overall_assessment="VLM analysis could not be parsed. Manual review recommended.",
            specific_issues=["Analysis unavailable due to API response parsing error."],
            strengths=[],
        )
    except Exception as e:
        logger.error(f"VLM API error: {e}")
        return VLMAnalysis(
            visual_hierarchy_score=5,
            cognitive_load_score=5,
            alignment_score=5,
            whitespace_score=5,
            overall_assessment="VLM analysis temporarily unavailable.",
            specific_issues=[f"API error: {str(e)}"],
            strengths=[],
        )
