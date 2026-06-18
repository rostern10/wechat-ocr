import os
import time
import json
from pathlib import Path
import cv2
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, Form, Query
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.ocr_engine import get_ocr, ocr_image
from app.layout_analyzer import analyze_layout
from app.formatter import format_json, format_text
from app.models import ErrorApiResponse

_ocr_loaded = False
STATIC_DIR = Path(__file__).parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ocr_loaded
    get_ocr()
    _ocr_loaded = True
    yield


app = FastAPI(title="WeChat Screenshot OCR", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health():
    gpu_available = False
    try:
        import paddle
        gpu_available = paddle.is_compiled_with_cuda() and paddle.device.get_device().startswith('gpu')
    except Exception:
        pass
    return {
        "status": "ok",
        "ocr_loaded": _ocr_loaded,
        "gpu_available": gpu_available,
        "model_version": "PP-OCRv6/medium",
    }


@app.post("/api/extract")
async def extract(
    image: UploadFile = File(...),
    format: str = Form(default="json"),
    debug: bool = Query(default=False),
):
    if image.content_type not in ("image/png", "image/jpeg", "image/jpg", "image/webp"):
        return JSONResponse(
            status_code=400,
            content=ErrorApiResponse(error="Unsupported file type").model_dump()
        )

    image_bytes = await image.read()

    if len(image_bytes) > 20 * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content=ErrorApiResponse(error="Image too large (max 20MB)").model_dump()
        )

    t0 = time.time()

    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        img_h, img_w = img.shape[:2]

        blocks = ocr_image(image_bytes)

        messages, debug_info = analyze_layout(blocks, img_w, img_h, img=img, debug=debug)

        elapsed = int((time.time() - t0) * 1000)

        result = format_json(messages, (img_w, img_h), elapsed)

        if debug:
            result['debug'] = debug_info

        if format == "text":
            return JSONResponse(
                content={"success": True, "text": format_text(messages), "stats": result.get('stats')}
            )
        elif format == "both":
            content = {**result, "text": format_text(messages)}
            return JSONResponse(content=content)
        else:
            return JSONResponse(content=result)

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=ErrorApiResponse(error=str(e)).model_dump()
        )
