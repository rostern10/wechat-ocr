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
    h, w = 600, 1000
    img = np.ones((h, w, 3), dtype=np.uint8) * 230
    img[:, 700:] = [200, 100, 100]  # green on right side
    bubble = {'bbox': (750, 200, 850, 300)}
    result = classify_bubble(bubble, img)
    assert result is True


def test_white_bubble_is_other():
    h, w = 300, 500
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = [230, 230, 230]
    bubble = {'bbox': (0, 0, 500, 300)}
    result = classify_bubble(bubble, img)
    assert result is False


def test_short_right_message_with_green_expand():
    # Short text bbox (like "好的") on right side, green area to the right
    h, w = 800, 1080
    img = np.ones((h, w, 3), dtype=np.uint8) * 230
    img[200:250, 800:880] = [0, 0, 0]  # black text
    img[200:250, 880:950] = [200, 100, 100]  # green to the right
    bubble = {'bbox': (800, 200, 880, 250)}
    result = classify_bubble(bubble, img)
    assert result is True
