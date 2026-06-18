import pytest
from app.models import (
    TextBlock, Bubble, ExtractStats, ExtractRequest,
    ExtractApiResponse, HealthApiResponse, ErrorApiResponse
)


def test_textblock_creation():
    tb = TextBlock(text="你好", box=[10, 20, 100, 20, 100, 50, 10, 50], score=0.99)
    assert tb.text == "你好"
    assert len(tb.box) == 8
    assert tb.score == 0.99


def test_bubble_creation():
    b = Bubble(
        index=1,
        sender="张三",
        is_self=False,
        messages=["明天见"],
        bbox=(60, 200, 420, 260),
        timestamp="14:30"
    )
    assert b.is_self is False
    assert b.sender == "张三"


def test_bubble_json_serialization():
    b = Bubble(
        index=1,
        sender=None,
        is_self=True,
        messages=["好的"],
        bbox=(500, 280, 900, 340)
    )
    data = b.model_dump()
    assert data["index"] == 1
    assert data["sender"] is None
    assert data["is_self"] is True
    assert data["timestamp"] is None


def test_health_response():
    r = HealthApiResponse(
        status="ok", ocr_loaded=True, gpu_available=True, model_version="PP-OCRv5"
    )
    data = r.model_dump()
    assert data["status"] == "ok"


def test_extract_error_response():
    r = ErrorApiResponse(success=False, error="no file uploaded")
    assert r.success is False
    assert "no file" in r.error
