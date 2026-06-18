import os
import sys
import pytest
import numpy as np
from unittest.mock import patch, MagicMock


def _setup_fake_paddleocr(mock_ocr_cls):
    fake_paddleocr = MagicMock()
    fake_paddleocr.PaddleOCR = mock_ocr_cls
    sys.modules['paddleocr'] = fake_paddleocr


def _cleanup_paddleocr():
    sys.modules.pop('paddleocr', None)


def _reset_engine():
    import app.ocr_engine as engine
    engine._ocr_instance = None
    return engine


def _make_ocr_result(rec_texts, rec_scores, dt_polys):
    class FakeResult(dict):
        pass
    r = FakeResult()
    r['rec_texts'] = rec_texts
    r['rec_scores'] = rec_scores
    r['dt_polys'] = dt_polys
    r['rec_polys'] = dt_polys
    return r


def test_get_ocr_returns_singleton():
    mock_ocr_cls = MagicMock()
    mock_instance = MagicMock()
    mock_ocr_cls.return_value = mock_instance

    _setup_fake_paddleocr(mock_ocr_cls)
    try:
        engine = _reset_engine()

        a = engine.get_ocr()
        b = engine.get_ocr()
        assert a is b
        mock_ocr_cls.assert_called_once()
    finally:
        _cleanup_paddleocr()


def test_ocr_image_returns_blocks():
    result = _make_ocr_result(
        rec_texts=["你好", "世界"],
        rec_scores=[0.99, 0.98],
        dt_polys=[
            np.array([[60, 200], [420, 200], [420, 260], [60, 260]]),
            np.array([[500, 280], [900, 280], [900, 340], [500, 340]]),
        ],
    )
    mock_ocr = MagicMock()
    mock_ocr.ocr.return_value = [result]

    mock_ocr_cls = MagicMock(return_value=mock_ocr)
    _setup_fake_paddleocr(mock_ocr_cls)
    try:
        with patch('app.ocr_engine.cv2.imdecode') as mock_imdecode:
            mock_imdecode.return_value = np.zeros((1000, 1000, 3), dtype=np.uint8)
            engine = _reset_engine()
            r = engine.ocr_image(b'\x00' * 100)

        assert len(r) == 2
        assert r[0]['text'] == '你好'
        assert r[0]['score'] == 0.99
    finally:
        _cleanup_paddleocr()


def test_ocr_image_empty_result():
    mock_ocr = MagicMock()
    mock_ocr.ocr.return_value = None

    mock_ocr_cls = MagicMock(return_value=mock_ocr)
    _setup_fake_paddleocr(mock_ocr_cls)
    try:
        with patch('app.ocr_engine.cv2.imdecode') as mock_imdecode:
            mock_imdecode.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
            engine = _reset_engine()
            r = engine.ocr_image(b'\x00' * 10)

        assert r == []
    finally:
        _cleanup_paddleocr()
