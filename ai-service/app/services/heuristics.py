import uuid
from loguru import logger

from app.models.schemas import (
    DetectedElement,
    TextElement,
    ContrastResult,
    HeuristicFinding,
    Severity,
)
from app.services.detector import MIN_INTERACTIVE_SIZE_PX, INTERACTIVE_LABELS

# How many elements per 1000x1000 px area is considered "dense"
COGNITIVE_LOAD_DENSITY_THRESHOLD = 0.025  # elements per px²


def _finding_id() -> str:
    return str(uuid.uuid4())[:8]


def rule_contrast_failures(contrast_results: list[ContrastResult]) -> list[HeuristicFinding]:
    """WCAG 1.4.3 — Contrast (Minimum)"""
    findings = []
    failures = [r for r in contrast_results if not r.passes_wcag]
    for f in failures:
        findings.append(
            HeuristicFinding(
                finding_id=_finding_id(),
                rule_id="WCAG-1.4.3",
                rule_name="Contrast (Minimum)",
                severity=Severity.CRITICAL,
                affected_element_ids=[f.element_id],
                description=f"Text '{f.text[:40]}' fails WCAG {f.wcag_level} contrast requirement.",
                evidence=(
                    f"Detected contrast ratio: {f.contrast_ratio}:1 "
                    f"(foreground {f.foreground_hex} on background {f.background_hex}). "
                    f"Required minimum: {f.required_ratio}:1."
                ),
                recommendation=(
                    f"Increase contrast between foreground ({f.foreground_hex}) "
                    f"and background ({f.background_hex}) to at least {f.required_ratio}:1. "
                    f"Consider darkening the text color or lightening/darkening the background."
                ),
            )
        )
    return findings


def rule_interactive_element_size(elements: list[DetectedElement]) -> list[HeuristicFinding]:
    """WCAG 2.5.8 — Target Size (Minimum) / Fitts's Law"""
    findings = []
    for elem in elements:
        if elem.label not in INTERACTIVE_LABELS:
            continue
        w, h = elem.bbox.width_px, elem.bbox.height_px
        if w < MIN_INTERACTIVE_SIZE_PX or h < MIN_INTERACTIVE_SIZE_PX:
            findings.append(
                HeuristicFinding(
                    finding_id=_finding_id(),
                    rule_id="WCAG-2.5.8",
                    rule_name="Target Size (Minimum)",
                    severity=Severity.WARNING,
                    affected_element_ids=[elem.element_id],
                    description=f"Interactive element '{elem.label}' is too small to tap/click comfortably.",
                    evidence=f"Detected size: {w}x{h}px. Minimum recommended: {MIN_INTERACTIVE_SIZE_PX}x{MIN_INTERACTIVE_SIZE_PX}px.",
                    recommendation=(
                        f"Increase the {elem.label} size to at least "
                        f"{MIN_INTERACTIVE_SIZE_PX}x{MIN_INTERACTIVE_SIZE_PX}px. "
                        f"Add padding if needed: padding: 12px 16px;"
                    ),
                )
            )
    return findings


def rule_cognitive_load(
    elements: list[DetectedElement], image_width: int, image_height: int
) -> list[HeuristicFinding]:
    """Nielsen Heuristic 8 — Aesthetic and Minimalist Design"""
    findings = []
    total_area = image_width * image_height
    if total_area == 0:
        return findings
    density = len(elements) / total_area
    if density > COGNITIVE_LOAD_DENSITY_THRESHOLD:
        findings.append(
            HeuristicFinding(
                finding_id=_finding_id(),
                rule_id="NIELSEN-8",
                rule_name="Aesthetic and Minimalist Design",
                severity=Severity.WARNING,
                affected_element_ids=[e.element_id for e in elements],
                description="The interface appears visually dense with many elements in a small area.",
                evidence=(
                    f"Detected {len(elements)} UI elements across a {image_width}x{image_height}px screen "
                    f"(density: {density:.4f} elements/px²). This may increase cognitive load."
                ),
                recommendation=(
                    "Consider grouping related elements, removing non-essential UI, "
                    "or distributing content across multiple screens. "
                    "Use whitespace generously to give each element room to breathe."
                ),
            )
        )
    return findings


def rule_missing_navigation(elements: list[DetectedElement]) -> list[HeuristicFinding]:
    """Nielsen Heuristic 1 — Visibility of System Status / Navigation"""
    findings = []
    has_navbar = any(e.label == "navbar" for e in elements)
    if not has_navbar and len(elements) > 5:
        findings.append(
            HeuristicFinding(
                finding_id=_finding_id(),
                rule_id="NIELSEN-1",
                rule_name="Visibility of System Status",
                severity=Severity.INFO,
                affected_element_ids=[],
                description="No navigation bar was detected on this screen.",
                evidence="YOLOv8 detected no 'navbar' element. Users may not know where they are within the product.",
                recommendation=(
                    "Ensure the interface has a visible navigation component "
                    "that indicates the user's current location within the product."
                ),
            )
        )
    return findings


def rule_text_hierarchy(text_elements: list[TextElement]) -> list[HeuristicFinding]:
    """Nielsen Heuristic 4 — Consistency and Standards — typographic hierarchy"""
    findings = []
    headings = [t for t in text_elements if t.is_heading]
    bodies = [t for t in text_elements if not t.is_heading]

    if text_elements and not headings:
        findings.append(
            HeuristicFinding(
                finding_id=_finding_id(),
                rule_id="NIELSEN-4",
                rule_name="Consistency and Standards",
                severity=Severity.WARNING,
                affected_element_ids=[t.element_id for t in text_elements],
                description="No clear heading hierarchy detected. All text appears to be a similar size.",
                evidence=(
                    f"All {len(text_elements)} text elements have estimated font sizes "
                    f"below the heading threshold (24px). No visual hierarchy is established."
                ),
                recommendation=(
                    "Use a clear typographic hierarchy: H1 for page title (24px+), "
                    "H2 for sections (18-20px), body text (14-16px). "
                    "This helps users scan and understand content structure quickly."
                ),
            )
        )
    return findings


def rule_no_interactive_elements(elements: list[DetectedElement]) -> list[HeuristicFinding]:
    """Nielsen Heuristic 3 — User Control — no interactive elements detected"""
    findings = []
    interactive = [e for e in elements if e.label in INTERACTIVE_LABELS]
    if not interactive and len(elements) > 3:
        findings.append(
            HeuristicFinding(
                finding_id=_finding_id(),
                rule_id="NIELSEN-3",
                rule_name="User Control and Freedom",
                severity=Severity.INFO,
                affected_element_ids=[],
                description="No interactive elements (buttons, inputs, links) detected on this screen.",
                evidence="This may be an informational screen, or interactive elements may not be visible in this screenshot.",
                recommendation=(
                    "If this is a non-informational screen, ensure interactive elements "
                    "are visually distinct (color, border, hover states) and easy to identify."
                ),
            )
        )
    return findings


def run_all_rules(
    elements: list[DetectedElement],
    text_elements: list[TextElement],
    contrast_results: list[ContrastResult],
    image_width: int,
    image_height: int,
) -> list[HeuristicFinding]:
    """Run all heuristic rules and return combined findings."""
    findings: list[HeuristicFinding] = []

    findings.extend(rule_contrast_failures(contrast_results))
    findings.extend(rule_interactive_element_size(elements))
    findings.extend(rule_cognitive_load(elements, image_width, image_height))
    findings.extend(rule_missing_navigation(elements))
    findings.extend(rule_text_hierarchy(text_elements))
    findings.extend(rule_no_interactive_elements(elements))

    critical = sum(1 for f in findings if f.severity == Severity.CRITICAL)
    warning = sum(1 for f in findings if f.severity == Severity.WARNING)
    info = sum(1 for f in findings if f.severity == Severity.INFO)
    logger.info(f"Heuristic engine: {critical} critical, {warning} warnings, {info} info findings")

    return findings
