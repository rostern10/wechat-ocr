import cv2
import numpy as np
from typing import Dict, Any


def classify_bubble(bubble: Dict[str, Any], image: np.ndarray) -> bool:
    x1, y1, x2, y2 = bubble['bbox']
    x_center = (x1 + x2) / 2
    img_w = image.shape[1]

    ratio = x_center / img_w

    if ratio < 0.45:
        return False
    if ratio > 0.55:
        return True

    return _classify_by_color(bubble, image)


def _classify_by_color(bubble: Dict[str, Any], image: np.ndarray) -> bool:
    x1, y1, x2, y2 = bubble['bbox']
    h, w = image.shape[:2]
    bbox_w = x2 - x1
    bbox_h = y2 - y1

    x_center = (x1 + x2) / 2
    is_right = x_center > w / 2

    # Sample the BUBBLE EDGE (not text area) to avoid emoji/emoji confusion.
    # Left-side bubbles: white edge to the LEFT of text
    # Right-side bubbles: green edge to the RIGHT of text
    if is_right:
        rx1 = max(0, x2 + 2)
        ry1 = max(0, y1 - 5)
        rx2 = min(w, x2 + 50)
        ry2 = min(h, y2 + 5)
    else:
        rx1 = max(0, x1 - 50)
        ry1 = max(0, y1 - 5)
        rx2 = min(w, x1 - 2)
        ry2 = min(h, y2 + 5)

    if rx2 <= rx1 or ry2 <= ry1:
        return is_right

    roi = image[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return is_right

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(hsv, np.array([40, 40, 40]), np.array([180, 255, 255]))
    green_ratio = np.count_nonzero(green_mask) / green_mask.size

    white_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 30, 255]))
    white_ratio = np.count_nonzero(white_mask) / white_mask.size

    if green_ratio > 0.08:
        return True
    if white_ratio > 0.12:
        return False

    return is_right
