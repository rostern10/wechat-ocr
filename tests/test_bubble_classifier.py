import numpy as np
from app.bubble_classifier import classify_bubble


def _make_img(w=1080, h=1920):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_left_position_is_other():
    img = _make_img()
    bubble = {'bbox': (50, 200, 300, 300)}
    result = classify_bubble(bubble, img)
    assert result is False


def test_right_position_is_self():
    img = _make_img()
    bubble = {'bbox': (700, 200, 950, 300)}
    result = classify_bubble(bubble, img)
    assert result is True


def test_ambiguous_position_falls_back_to_color():
    img = _make_img()
    bubble = {'bbox': (400, 200, 600, 300)}
    result = classify_bubble(bubble, img)
    assert isinstance(result, bool)


def test_green_bubble_is_self():
    h, w = 300, 500
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = [200, 100, 100]
    bubble = {'bbox': (0, 0, 500, 300)}
    result = classify_bubble(bubble, img)
    assert result is True


def test_white_bubble_is_other():
    h, w = 300, 500
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = [230, 230, 230]
    bubble = {'bbox': (0, 0, 500, 300)}
    result = classify_bubble(bubble, img)
    assert result is False
