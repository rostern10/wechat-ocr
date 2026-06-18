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
    mock_ocr = MagicMock()
    mock_ocr.ocr.return_value = [
        [
            [[[60, 200], [420, 200], [420, 260], [60, 260]], ["你好", 0.99]],
            [[[500, 280], [900, 280], [900, 340], [500, 340]], ["世界", 0.98]],
        ]
    ]

    mock_ocr_cls = MagicMock(return_value=mock_ocr)
    _setup_fake_paddleocr(mock_ocr_cls)
    try:
        with patch('app.ocr_engine.cv2.imdecode') as mock_imdecode:
            mock_imdecode.return_value = np.zeros((1000, 1000, 3), dtype=np.uint8)
            engine = _reset_engine()
            result = engine.ocr_image(b'\x00' * 100)

        assert len(result) == 2
        assert result[0]['text'] == '你好'
        assert result[0]['score'] == 0.99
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
            result = engine.ocr_image(b'\x00' * 10)

        assert result == []
    finally:
        _cleanup_paddleocr()


def test_ocr_image_uses_model_dir_env(monkeypatch):
    monkeypatch.setenv('MODEL_DIR', '/tmp/test_models')

    mock_ocr_cls = MagicMock()
    mock_instance = MagicMock()
    mock_ocr_cls.return_value = mock_instance

    _setup_fake_paddleocr(mock_ocr_cls)
    try:
        with patch('os.makedirs') as mock_makedirs:
            import app.ocr_engine as engine
            engine._ocr_instance = None
            engine.get_ocr()
            mock_makedirs.assert_called_with('/tmp/test_models', exist_ok=True)
    finally:
        _cleanup_paddleocr()
