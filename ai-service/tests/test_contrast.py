from app.services.contrast import contrast_ratio, relative_luminance, rgb_to_hex


def test_contrast_ratio_black_on_white():
    """Black on white should be exactly 21:1."""
    ratio = contrast_ratio((0, 0, 0), (255, 255, 255))
    assert abs(ratio - 21.0) < 0.1


def test_contrast_ratio_white_on_white():
    """Same color should be 1:1."""
    ratio = contrast_ratio((255, 255, 255), (255, 255, 255))
    assert abs(ratio - 1.0) < 0.01


def test_contrast_ratio_wcag_fail():
    """Light gray on white — known WCAG failure."""
    ratio = contrast_ratio((200, 200, 200), (255, 255, 255))
    assert ratio < 4.5


def test_contrast_ratio_wcag_pass():
    """Dark blue on white — should pass WCAG AA."""
    ratio = contrast_ratio((26, 86, 219), (255, 255, 255))
    assert ratio >= 4.5


def test_rgb_to_hex():
    assert rgb_to_hex(255, 255, 255) == "#FFFFFF"
    assert rgb_to_hex(0, 0, 0) == "#000000"
    assert rgb_to_hex(26, 86, 219) == "#1A56DB"
