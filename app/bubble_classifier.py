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
    x1_c = max(0, x1 + 5)
    y1_c = max(0, y1 + 5)
    x2_c = min(image.shape[1], x2 - 5)
    y2_c = min(image.shape[0], y2 - 5)

    if x2_c <= x1_c or y2_c <= y1_c:
        return True

    roi = image[y1_c:y2_c, x1_c:x2_c]
    if roi.size == 0:
        return True

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(hsv, np.array([60, 30, 30]), np.array([180, 255, 255]))
    green_ratio = np.count_nonzero(green_mask) / green_mask.size

    white_mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 20, 255]))
    white_ratio = np.count_nonzero(white_mask) / white_mask.size

    if green_ratio > 0.15:
        return True
    if white_ratio > 0.3:
        return False

    return True
