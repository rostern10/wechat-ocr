import cv2
import numpy as np
from typing import Dict, Any


def classify_bubble(bubble: Dict[str, Any], image: np.ndarray) -> bool:
    x1, y1, x2, y2 = bubble['bbox']
    x_center = (x1 + x2) / 2
    img_w = image.shape[1]

    ratio = x_center / img_w

    if ratio < 0.40:
        return False
    if ratio > 0.60:
        return True

    return _classify_by_color(bubble, image)


def _classify_by_color(bubble: Dict[str, Any], image: np.ndarray) -> bool:
    x1, y1, x2, y2 = bubble['bbox']
    h, w = image.shape[:2]
    bbox_w = x2 - x1

    x_center = (x1 + x2) / 2
    is_right = x_center > w / 2

    # Sample edge area + text-adjacent area for robust color detection
    if is_right:
        # Right-side: sample right edge (green bubble) + area right of text
        rx1 = max(0, x2 + 5)
        ry1 = max(0, y1 - 3)
        rx2 = min(w, x2 + 80)
        ry2 = min(h, y2 + 3)
    else:
        # Left-side: sample left edge (white bubble) + area right of text for double-check
        rx1 = max(0, x1 - 80)
        ry1 = max(0, y1 - 3)
        rx2 = min(w, x1 - 5)
        ry2 = min(h, y2 + 3)

    if rx2 <= rx1 or ry2 <= ry1:
        return is_right

    roi = image[ry1:ry2, rx1:rx2]
    if roi.size < 10:
        return is_right

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Stricter green detection: high saturation + specific hue
    green_mask = cv2.inRange(hsv, np.array([40, 50, 50]), np.array([160, 255, 255]))
    green_ratio = np.count_nonzero(green_mask) / green_mask.size

    # White detection: very bright, low saturation
    white_mask = cv2.inRange(hsv, np.array([0, 0, 190]), np.array([180, 30, 255]))
    white_ratio = np.count_nonzero(white_mask) / white_mask.size

    if green_ratio > 0.06:
        return True
    if white_ratio > 0.10:
        return False

    return is_right
