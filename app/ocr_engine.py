import os
import numpy as np
import cv2

_ocr_instance = None


def get_ocr():
    global _ocr_instance
    if _ocr_instance is None:
        from paddleocr import PaddleOCR

        _ocr_instance = PaddleOCR(
            lang='ch',
            ocr_version='PP-OCRv5',
            use_doc_orientation_classify=False,
            use_textline_orientation=False,
        )
    return _ocr_instance


def ocr_image(image_bytes: bytes):
    ocr = get_ocr()
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    result = ocr.ocr(img)
    if result is None or len(result) == 0:
        return []
    ocr_result = result[0]
    rec_texts = ocr_result['rec_texts']
    if rec_texts is None or len(rec_texts) == 0:
        return []
    rec_scores = ocr_result.get('rec_scores', [])
    polygons = ocr_result.get('dt_polys') or ocr_result.get('rec_polys', [])
    blocks = []
    for i, text in enumerate(rec_texts):
        if text is None or not text.strip():
            continue
        score = rec_scores[i] if i < len(rec_scores) else 0.0
        if i < len(polygons) and len(polygons[i]) >= 4:
            poly = polygons[i]
            flat_box = [int(c) for pt in poly[:4] for c in pt]
        else:
            flat_box = [0, 0, 0, 0, 0, 0, 0, 0]
        blocks.append({'text': text.strip(), 'box': flat_box, 'score': float(score)})
    return blocks
