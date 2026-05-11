from app.models.schemas import DetectedElement, BoundingBox, Severity
from app.services.heuristics import rule_interactive_element_size, rule_missing_navigation


def make_element(label, w_px, h_px):
    return DetectedElement(
        element_id="test01",
        label=label,
        confidence=0.9,
        bbox=BoundingBox(
            x=0.1,
            y=0.1,
            width=0.1,
            height=0.1,
            x_px=100,
            y_px=100,
            width_px=w_px,
            height_px=h_px,
        ),
    )


def test_small_button_flagged():
    small_button = make_element("button", 20, 20)
    findings = rule_interactive_element_size([small_button])
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARNING
    assert findings[0].rule_id == "WCAG-2.5.8"


def test_large_button_passes():
    large_button = make_element("button", 120, 44)
    findings = rule_interactive_element_size([large_button])
    assert len(findings) == 0


def test_missing_navbar_flagged():
    elements = [make_element("button", 100, 44) for _ in range(6)]
    findings = rule_missing_navigation(elements)
    assert len(findings) == 1


def test_navbar_present_no_finding():
    elements = [make_element("navbar", 800, 60)]
    findings = rule_missing_navigation(elements)
    assert len(findings) == 0
