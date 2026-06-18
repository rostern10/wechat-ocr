import os
import sys
import pytest
import numpy as np
import cv2
from unittest.mock import patch, MagicMock


@pytest.fixture(autouse=True)
def mock_paddleocr():
    mock_instance = MagicMock()
    mock_instance.ocr.return_value = [
        [
            [[[60, 200], [420, 200], [420, 260], [60, 260]], ["你好", 0.99]],
            [[[500, 280], [900, 280], [900, 340], [500, 340]], ["你好呀", 0.98]],
        ]
    ]

    mock_ocr_cls = MagicMock(return_value=mock_instance)
    fake_paddleocr = MagicMock()
    fake_paddleocr.PaddleOCR = mock_ocr_cls
    sys.modules['paddleocr'] = fake_paddleocr

    import app.ocr_engine as engine
    engine._ocr_instance = None

    yield

    sys.modules.pop('paddleocr', None)


@pytest.fixture
def test_image_bytes():
    img = np.zeros((800, 1080, 3), dtype=np.uint8)
    img[200:260, 60:420] = [200, 200, 200]
    img[280:340, 500:900] = [100, 120, 100]
    _, buf = cv2.imencode('.png', img)
    return buf.tobytes()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.main import app

    import app.ocr_engine as engine
    engine._ocr_instance = MagicMock()
    engine._ocr_instance.ocr.return_value = [
        [
            [[[60, 200], [420, 200], [420, 260], [60, 260]], ["你好", 0.99]],
            [[[500, 280], [900, 280], [900, 340], [500, 340]], ["你好呀", 0.98]],
        ]
    ]

    with TestClient(app) as c:
        yield c
