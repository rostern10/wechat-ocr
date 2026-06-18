import os
import numpy as np
import cv2

_ocr_instance = None


def get_ocr():
    global _ocr_instance
    if _ocr_instance is None:
        from paddleocr import PaddleOCR

        model_dir = os.environ.get('MODEL_DIR', './models')
        os.makedirs(model_dir, exist_ok=True)

        _ocr_instance = PaddleOCR(
            lang='ch',
            ocr_version='PP-OCRv5',
            use_doc_orientation_classify=False,
            det_model_dir=os.path.join(model_dir, 'det'),
            rec_model_dir=os.path.join(model_dir, 'rec'),
            cls_model_dir=os.path.join(model_dir, 'cls'),
        )
    return _ocr_instance


def ocr_image(image_bytes: bytes):
    ocr = get_ocr()
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    result = ocr.ocr(img, cls=False)
    if result is None or result[0] is None:
        return []
    blocks = []
    for line in result[0]:
        box = line[0]
        text, score = line[1]
        flat_box = [int(c) for point in box for c in point]
        blocks.append({'text': text, 'box': flat_box, 'score': score})
    return blocks
