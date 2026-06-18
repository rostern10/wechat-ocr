from pydantic import BaseModel
from typing import List, Optional, Tuple


class TextBlock(BaseModel):
    text: str
    box: Tuple[int, int, int, int, int, int, int, int]
    score: float


class Bubble(BaseModel):
    index: int
    sender: Optional[str] = None
    is_self: bool
    messages: List[str]
    bbox: Tuple[int, int, int, int]
    timestamp: Optional[str] = None


class ExtractStats(BaseModel):
    total: int
    self_count: int
    other_count: int
    elapsed_ms: int


class ExtractRequest(BaseModel):
    format: Optional[str] = "json"


class ExtractApiResponse(BaseModel):
    success: bool = True
    data: Optional[dict] = None
    text: Optional[str] = None
    stats: Optional[ExtractStats] = None


class HealthApiResponse(BaseModel):
    status: str
    ocr_loaded: bool
    gpu_available: bool
    model_version: str


class ErrorApiResponse(BaseModel):
    success: bool = False
    error: str
