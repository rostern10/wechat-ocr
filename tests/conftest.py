import os
import sys
import pytest
import numpy as np
import cv2
from unittest.mock import patch, MagicMock


class _FakeOCRResult(dict):
    pass


def _make_ocr_result(rec_texts, rec_scores, dt_polys):
    r = _FakeOCRResult()
    r['rec_texts'] = rec_texts
    r['rec_scores'] = rec_scores
    r['dt_polys'] = dt_polys
    r['rec_polys'] = dt_polys
    r['input_path'] = None
    r['page_index'] = None
    return r


@pytest.fixture(autouse=True)
def mock_paddleocr():
    result = _make_ocr_result(
        rec_texts=["你好", "你好呀"],
        rec_scores=[0.99, 0.98],
        dt_polys=[
            np.array([[60, 200], [420, 200], [420, 260], [60, 260]]),
            np.array([[500, 280], [900, 280], [900, 340], [500, 340]]),
        ],
    )
    mock_instance = MagicMock()
    mock_instance.ocr.return_value = [result]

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
    img = np.zeros((1000, 1080, 3), dtype=np.uint8)
    # Put text in the middle region (between 12% and 88% height)
    img[300:360, 60:420] = [200, 200, 200]
    img[380:440, 500:900] = [100, 120, 100]
    _, buf = cv2.imencode('.png', img)
    return buf.tobytes()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.main import app

    result = _make_ocr_result(
        rec_texts=["你好", "你好呀"],
        rec_scores=[0.99, 0.98],
        dt_polys=[
            np.array([[60, 200], [420, 200], [420, 260], [60, 260]]),
            np.array([[500, 280], [900, 280], [900, 340], [500, 340]]),
        ],
    )
    import app.ocr_engine as engine
    engine._ocr_instance = MagicMock()
    engine._ocr_instance.ocr.return_value = [result]

    with TestClient(app) as c:
        yield c
