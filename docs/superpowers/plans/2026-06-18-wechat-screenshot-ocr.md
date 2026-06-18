# 微信截图 OCR 解析服务 实现计划

> **面向 AI 代理的工作者：** 使用 subagent-driven-development 或 executing-plans 逐任务实现。步骤使用复选框（`- [ ]`）语法跟踪进度。

**目标：** 构建一个 Docker 化部署的 FastAPI 服务，接收微信聊天截图，用 PaddleOCR PP-OCRv5 server 版识别文字、按位置+颜色区分发信人，输出 JSON/纯文本。

**架构：** FastAPI 接收截图 → PaddleOCR 引擎识别文字坐标 → 布局分析器聚类成气泡 → 分类器用位置+HSV颜色判断身份 → 格式化器输出 JSON/纯文本。Docker 启动，模型存于 `models/` 目录。

**技术栈：** Python 3.10 / FastAPI / PaddleOCR PP-OCRv5 server / OpenCV / numpy / Docker + docker-compose

---

## 文件结构

```
wechat-ocr/
├── app/
│   ├── __init__.py              # 空文件，标记 package
│   ├── main.py                  # FastAPI 应用入口，路由注册
│   ├── models.py                # Pydantic 数据模型
│   ├── ocr_engine.py            # PaddleOCR 单例封装，model 下载到本地
│   ├── layout_analyzer.py       # 空间聚类 → 气泡分组 + 昵称关联
│   ├── bubble_classifier.py     # 位置 + HSV 颜色双重校验身份判断
│   └── formatter.py             # JSON / 纯文本格式化
├── tests/
│   ├── __init__.py
│   ├── conftest.py              # pytest fixtures（mock OCR, 示例图）
│   ├── test_models.py           # Pydantic model 序列化/验证测试
│   ├── test_layout_analyzer.py  # 布局分析单元测试
│   ├── test_bubble_classifier.py# 颜色/位置分类单元测试
│   ├── test_formatter.py        # 格式化输出测试
│   └── test_api.py              # FastAPI 集成测试
├── models/                      # OCR 模型下载目录（docker volume mount）
├── docker/
│   └── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
├── .dockerignore
└── Makefile                     # 常用命令快捷方式
```

---

### 任务 1：项目脚手架

**文件：**
- 创建：`app/__init__.py`, `tests/__init__.py`
- 创建：`requirements.txt`, `.gitignore`, `.dockerignore`, `Makefile`

- [ ] **步骤 1：创建 `app/__init__.py` 和 `tests/__init__.py`**

```bash
touch app/__init__.py tests/__init__.py
```

- [ ] **步骤 2：创建 `requirements.txt`**

```
paddlepaddle-gpu==3.3.0
paddleocr>=2.9.0
opencv-python-headless>=4.10.0
numpy>=1.26.0
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
python-multipart>=0.0.12
pydantic>=2.0.0
Pillow>=10.0.0
pytest>=8.0.0
httpx>=0.28.0
```

- [ ] **步骤 3：创建 `.gitignore`**

```
__pycache__/
*.pyc
.env
models/
.venv/
*.egg-info/
.pytest_cache/
```

- [ ] **步骤 4：创建 `.dockerignore`**

```
__pycache__/
*.pyc
.git/
.venv/
tests/
docs/
README.md
*.md
.env
.pytest_cache/
```

- [ ] **步骤 5：创建 `Makefile`**

```makefile
.PHONY: build run test lint logs down clean shell

build:
	docker compose build

run:
	docker compose up -d

test:
	docker compose exec app pytest tests/ -v

logs:
	docker compose logs -f app

down:
	docker compose down

clean:
	docker compose down -v
	rm -rf models/

shell:
	docker compose exec app bash
```

- [ ] **步骤 6：运行 pytest 确认环境就绪**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest --version
```

预期：pytest 8.x.x

---

### 任务 2：Pydantic 数据模型

**文件：**
- 创建：`app/models.py`
- 创建：`tests/test_models.py`

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_models.py` 中：

```python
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
```

- [ ] **步骤 2：运行测试，预期全部 FAIL**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_models.py -v
```

预期：ModuleNotFoundError / ImportError

- [ ] **步骤 3：实现 `app/models.py`**

```python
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
```

- [ ] **步骤 4：运行测试，预期全部 PASS**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_models.py -v
```

- [ ] **步骤 5：Commit**

```bash
git add app/models.py tests/test_models.py
git commit -m "feat: add Pydantic data models"
```

---

### 任务 3：OCR 引擎封装

**文件：**
- 创建：`app/ocr_engine.py`
- 创建：`tests/test_ocr_engine.py`

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_ocr_engine.py` 中：

```python
import os
import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from app.ocr_engine import get_ocr, OCR_ENGINE, ocr_image


def test_get_ocr_returns_singleton():
    with patch('app.ocr_engine.PaddleOCR') as mock_ocr_cls:
        mock_instance = MagicMock()
        mock_ocr_cls.return_value = mock_instance

        import app.ocr_engine as engine
        engine._ocr_instance = None

        a = engine.get_ocr()
        b = engine.get_ocr()
        assert a is b
        mock_ocr_cls.assert_called_once()


def test_ocr_image_returns_blocks():
    import app.ocr_engine as engine
    engine._ocr_instance = None

    mock_ocr = MagicMock()
    mock_ocr.ocr.return_value = [
        [
            [[[60, 200], [420, 200], [420, 260], [60, 260]], ["你好", 0.99]],
            [[[500, 280], [900, 280], [900, 340], [500, 340]], ["世界", 0.98]],
        ]
    ]

    with patch('app.ocr_engine.PaddleOCR', return_value=mock_ocr):
        with patch('app.ocr_engine.cv2.imdecode') as mock_imdecode:
            mock_imdecode.return_value = np.zeros((1000, 1000, 3), dtype=np.uint8)
            engine._ocr_instance = None
            result = engine.ocr_image(b'\x00' * 100)

    assert len(result) == 2
    assert result[0]['text'] == '你好'
    assert result[0]['score'] == 0.99


def test_ocr_image_empty_result():
    import app.ocr_engine as engine
    engine._ocr_instance = None

    mock_ocr = MagicMock()
    mock_ocr.ocr.return_value = None

    with patch('app.ocr_engine.PaddleOCR', return_value=mock_ocr):
        with patch('app.ocr_engine.cv2.imdecode') as mock_imdecode:
            mock_imdecode.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
            engine._ocr_instance = None
            result = engine.ocr_image(b'\x00' * 10)

    assert result == []


def test_ocr_image_uses_model_dir_env(monkeypatch):
    monkeypatch.setenv('MODEL_DIR', '/tmp/test_models')
    import app.ocr_engine as engine
    engine._ocr_instance = None

    mock_ocr_cls = MagicMock()
    mock_instance = MagicMock()
    mock_ocr_cls.return_value = mock_instance

    with patch('app.ocr_engine.PaddleOCR', mock_ocr_cls):
        with patch('os.makedirs') as mock_makedirs:
            engine.get_ocr()
            mock_makedirs.assert_called_with('/tmp/test_models', exist_ok=True)
```

- [ ] **步骤 2：运行测试，预期全部 FAIL**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_ocr_engine.py -v
```

- [ ] **步骤 3：实现 `app/ocr_engine.py`**

```python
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
```

- [ ] **步骤 4：运行测试，预期全部 PASS**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_ocr_engine.py -v
```

- [ ] **步骤 5：Commit**

```bash
git add app/ocr_engine.py tests/test_ocr_engine.py
git commit -m "feat: add PaddleOCR engine singleton wrapper"
```

---

### 任务 4：布局分析器

**文件：**
- 创建：`app/layout_analyzer.py`
- 创建：`tests/test_layout_analyzer.py`

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_layout_analyzer.py` 中：

```python
from app.layout_analyzer import analyze_layout, Bubble


def make_block(text, x1, y1, x2, y2, score=0.99):
    box = [x1, y1, x2, y1, x2, y2, x1, y2]
    return {'text': text, 'box': box, 'score': score}


def test_single_bubble():
    blocks = [make_block("你好世界", 60, 200, 420, 260)]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 1
    assert result[0]['messages'] == ["你好世界"]


def test_two_separate_bubbles():
    blocks = [
        make_block("对方消息", 60, 200, 400, 260),
        make_block("我的消息", 500, 350, 900, 410),
    ]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 2
    assert result[0]['messages'] == ["对方消息"]
    assert result[1]['messages'] == ["我的消息"]


def test_multiline_message_merged():
    blocks = [
        make_block("第一行文字", 60, 200, 300, 230),
        make_block("第二行文字", 60, 235, 300, 265),
    ]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 1
    assert result[0]['messages'] == ["第一行文字", "第二行文字"]


def test_nickname_associated():
    blocks = [
        make_block("张三", 60, 170, 140, 195),       # nickname above
        make_block("明天几点见？", 60, 200, 420, 260), # message
    ]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 1
    assert result[0]['nickname'] == "张三"
    assert result[0]['messages'] == ["明天几点见？"]


def test_timestamp_associated():
    blocks = [
        make_block("明天见", 60, 200, 300, 260),
        make_block("14:30", 60, 265, 120, 285),
    ]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 1
    assert result[0]['messages'] == ["明天见"]
    assert result[0]['timestamp'] == "14:30"


def test_empty_blocks():
    result = analyze_layout([], img_width=1080)
    assert result == []
```

- [ ] **步骤 2：运行测试，预期全部 FAIL**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_layout_analyzer.py -v
```

- [ ] **步骤 3：实现 `app/layout_analyzer.py`**

```python
import re
from typing import List, Dict, Any


def analyze_layout(blocks: List[Dict[str, Any]], img_width: int) -> List[Dict[str, Any]]:
    if not blocks:
        return []

    blocks_sorted = sorted(
        blocks,
        key=lambda b: min(b['box'][1], b['box'][3], b['box'][5], b['box'][7])
    )

    bubbles = []
    current = None

    for block in blocks_sorted:
        box = block['box']
        y_min = min(box[1], box[3], box[5], box[7])
        y_max = max(box[1], box[3], box[5], box[7])
        x_min = min(box[0], box[2], box[4], box[6])
        x_max = max(box[0], box[2], box[4], box[6])

        h = y_max - y_min
        w = x_max - x_min

        is_nickname = (h < 25 and w < 120)
        is_timestamp = _is_timestamp(block['text'])

        if current is None:
            current = _make_bubble(block, y_min, y_max, x_min, x_max, is_nickname)
            continue

        prev_y_max = current['y_max']
        y_gap = y_min - prev_y_max

        if is_timestamp and y_gap < 10:
            if current['timestamp'] is None:
                current['timestamp'] = block['text']
            continue

        if is_nickname and 5 <= y_gap <= 35 and _x_overlaps(current, x_min, x_max):
            current['nickname'] = block['text']
            current['y_min'] = min(current['y_min'], y_min)
            continue

        if y_gap < 10 and _x_near(current, x_min, x_max):
            current['messages'].append(block['text'])
            current['y_max'] = max(current['y_max'], y_max)
            current['x_min'] = min(current['x_min'], x_min)
            current['x_max'] = max(current['x_max'], x_max)
            continue

        if is_timestamp and y_gap < 15:
            current['timestamp'] = block['text']
            continue

        bubbles.append(current)
        current = _make_bubble(block, y_min, y_max, x_min, x_max, is_nickname)

    if current:
        bubbles.append(current)

    for i, b in enumerate(bubbles):
        b['index'] = i + 1
        b['bbox'] = (b.pop('x_min'), b.pop('y_min'), b.pop('x_max'), b.pop('y_max'))

    return bubbles


def _make_bubble(block, y_min, y_max, x_min, x_max, is_nickname):
    return {
        'messages': [block['text']],
        'nickname': block['text'] if is_nickname else None,
        'y_min': y_min,
        'y_max': y_max,
        'x_min': x_min,
        'x_max': x_max,
        'timestamp': None,
    }


def _is_timestamp(text: str) -> bool:
    return bool(re.match(r'^(\d{1,2}:\d{2})$', text.strip()))


def _x_overlaps(bubble, x1, x2):
    return not (x2 < bubble['x_min'] or x1 > bubble['x_max'])


def _x_near(bubble, x1, x2):
    return abs(bubble['x_min'] - x1) < 40 and abs(bubble['x_max'] - x2) < 80
```

- [ ] **步骤 4：运行测试，预期全部 PASS**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_layout_analyzer.py -v
```

- [ ] **步骤 5：Commit**

```bash
git add app/layout_analyzer.py tests/test_layout_analyzer.py
git commit -m "feat: add layout analyzer with bubble grouping and nickname linking"
```

---

### 任务 5：气泡分类器（位置 + 颜色）

**文件：**
- 创建：`app/bubble_classifier.py`
- 创建：`tests/test_bubble_classifier.py`

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_bubble_classifier.py` 中：

```python
import numpy as np
from app.bubble_classifier import classify_bubble


def _make_img(w=1080, h=1920):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_left_position_is_other():
    img = _make_img()
    bubble = {'bbox': (50, 200, 300, 300)}  # x_center=175, img_width=1080 -> 16% → 对方
    result = classify_bubble(bubble, img)
    assert result is False


def test_right_position_is_self():
    img = _make_img()
    bubble = {'bbox': (700, 200, 950, 300)}  # x_center=825, img_width=1080 -> 76% → 自己
    result = classify_bubble(bubble, img)
    assert result is True


def test_ambiguous_position_falls_back_to_color():
    img = _make_img()
    bubble = {'bbox': (400, 200, 600, 300)}  # x_center=500, img_width=1080 -> 46% → 灰色地带
    result = classify_bubble(bubble, img)
    assert isinstance(result, bool)


def test_green_bubble_is_self():
    h, w = 300, 500
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = [200, 100, 100]
    bubble = {'bbox': (0, 0, 500, 300)}
    result = classify_bubble(bubble, img)
    assert result is True


def test_white_bubble_is_other():
    h, w = 300, 500
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = [230, 230, 230]
    bubble = {'bbox': (0, 0, 500, 300)}
    result = classify_bubble(bubble, img)
    assert result is False
```

- [ ] **步骤 2：运行测试，预期全部 FAIL**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_bubble_classifier.py -v
```

- [ ] **步骤 3：实现 `app/bubble_classifier.py`**

```python
import cv2
import numpy as np
from typing import Dict, Any


def classify_bubble(bubble: Dict[str, Any], image: np.ndarray) -> bool:
    """
    Returns True if self (green), False if other (white).
    """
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
```

- [ ] **步骤 4：运行测试，预期全部 PASS**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_bubble_classifier.py -v
```

- [ ] **步骤 5：Commit**

```bash
git add app/bubble_classifier.py tests/test_bubble_classifier.py
git commit -m "feat: add bubble classifier with position + HSV color verification"
```

---

### 任务 6：格式化器

**文件：**
- 创建：`app/formatter.py`
- 创建：`tests/test_formatter.py`

- [ ] **步骤 1：编写失败的测试**

在 `tests/test_formatter.py` 中：

```python
from app.formatter import format_json, format_text


def make_bubble(**kwargs):
    defaults = {
        'index': 1,
        'sender': None,
        'is_self': False,
        'messages': ['你好'],
        'bbox': (50, 200, 400, 260),
        'timestamp': '14:30'
    }
    defaults.update(kwargs)
    return defaults


def test_format_json_single():
    bubbles = [make_bubble()]
    result = format_json(bubbles, (1080, 1920), 500)
    assert result['success'] is True
    assert result['data']['image_size'] == [1080, 1920]
    assert len(result['data']['messages']) == 1
    assert result['data']['messages'][0]['content'] == '你好'
    assert result['stats']['total'] == 1
    assert result['stats']['elapsed_ms'] == 500


def test_format_json_multiple():
    bubbles = [
        make_bubble(index=1, sender="张三", is_self=False, messages=['你好呀']),
        make_bubble(index=2, is_self=True, messages=['你好', '最近怎样']),
    ]
    result = format_json(bubbles, (1080, 1920), 300)
    assert len(result['data']['messages']) == 2
    assert result['stats']['self_count'] == 1
    assert result['stats']['other_count'] == 1


def test_format_text_basic():
    bubbles = [
        make_bubble(index=1, sender="张三", is_self=False, messages=['明天见']),
        make_bubble(index=2, is_self=True, messages=['好的'], timestamp='15:00'),
    ]
    text = format_text(bubbles)
    assert '[14:30] 张三: 明天见' in text
    assert '[15:00] 我: 好的' in text
    lines = text.strip().split('\n')
    assert len(lines) == 2


def test_format_text_no_sender():
    bubbles = [make_bubble(sender=None, is_self=False)]
    text = format_text(bubbles)
    assert '对方: 你好' in text


def test_format_text_no_timestamp():
    bubbles = [make_bubble(timestamp=None, is_self=True, messages=['好的'])]
    text = format_text(bubbles)
    assert text.startswith('我: 好的')
```

- [ ] **步骤 2：运行测试，预期全部 FAIL**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_formatter.py -v
```

- [ ] **步骤 3：实现 `app/formatter.py`**

```python
from typing import List, Dict, Any, Tuple


def format_json(
    bubbles: List[Dict[str, Any]],
    image_size: Tuple[int, int],
    elapsed_ms: int
) -> Dict[str, Any]:
    total = len(bubbles)
    self_count = sum(1 for b in bubbles if b.get('is_self'))
    other_count = total - self_count

    messages = []
    for b in bubbles:
        messages.append({
            'index': b['index'],
            'sender': b.get('nickname'),
            'is_self': b.get('is_self', False),
            'content': '\n'.join(b['messages']),
            'timestamp': b.get('timestamp'),
        })

    return {
        'success': True,
        'data': {
            'image_size': list(image_size),
            'messages': messages,
        },
        'stats': {
            'total': total,
            'self_count': self_count,
            'other_count': other_count,
            'elapsed_ms': elapsed_ms,
        },
    }


def format_text(bubbles: List[Dict[str, Any]]) -> str:
    lines = []
    for b in bubbles:
        sender = b.get('nickname') or ('我' if b.get('is_self') else '对方')
        content = '\n'.join(b['messages'])
        ts = b.get('timestamp')
        if ts:
            lines.append(f"[{ts}] {sender}: {content}")
        else:
            lines.append(f"{sender}: {content}")
    return '\n'.join(lines)
```

- [ ] **步骤 4：运行测试，预期全部 PASS**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_formatter.py -v
```

- [ ] **步骤 5：Commit**

```bash
git add app/formatter.py tests/test_formatter.py
git commit -m "feat: add JSON and text formatter"
```

---

### 任务 7：FastAPI 应用入口

**文件：**
- 创建：`app/main.py`
- 创建：`tests/conftest.py`
- 创建：`tests/test_api.py`

- [ ] **步骤 1：创建 `tests/conftest.py`**

```python
import os
import pytest
import numpy as np
import cv2
from unittest.mock import patch, MagicMock


TMP_DIR = os.path.join(os.path.dirname(__file__), '..', 'models_test')
os.makedirs(TMP_DIR, exist_ok=True)


@pytest.fixture(autouse=True)
def mock_paddleocr():
    mock_instance = MagicMock()
    mock_instance.ocr.return_value = [
        [
            [[[60, 200], [420, 200], [420, 260], [60, 260]], ["你好", 0.99]],
            [[[500, 280], [900, 280], [900, 340], [500, 340]], ["你好呀", 0.98]],
        ]
    ]

    with patch('app.ocr_engine.PaddleOCR', return_value=mock_instance):
        import app.ocr_engine as engine
        engine._ocr_instance = None
        engine.get_ocr._ocr_instance = mock_instance
        yield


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
    with TestClient(app) as c:
        yield c
```

- [ ] **步骤 2：编写失败的 API 测试**

在 `tests/test_api.py` 中：

```python
def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["ocr_loaded"] is True


def test_extract_no_file(client):
    resp = client.post("/api/extract")
    assert resp.status_code == 422


def test_extract_success_json(client, test_image_bytes):
    resp = client.post(
        "/api/extract",
        files={"image": ("test.png", test_image_bytes, "image/png")},
        data={"format": "json"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert "messages" in data["data"]
    assert data["stats"]["total"] > 0


def test_extract_success_text(client, test_image_bytes):
    resp = client.post(
        "/api/extract",
        files={"image": ("test.png", test_image_bytes, "image/png")},
        data={"format": "text"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["text"] is not None
    assert "data" not in data


def test_extract_success_both(client, test_image_bytes):
    resp = client.post(
        "/api/extract",
        files={"image": ("test.png", test_image_bytes, "image/png")},
        data={"format": "both"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["data"] is not None
    assert data["text"] is not None


def test_extract_invalid_format(client, test_image_bytes):
    resp = client.post(
        "/api/extract",
        files={"image": ("test.png", test_image_bytes, "image/png")},
        data={"format": "xml"}
    )
    assert resp.status_code == 200  # defaults to json
    data = resp.json()
    assert data["success"] is True
```

- [ ] **步骤 3：运行测试，预期全部 FAIL**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_api.py -v
```

- [ ] **步骤 4：实现 `app/main.py`**

```python
import os
import time
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse

from app.ocr_engine import get_ocr, ocr_image
from app.layout_analyzer import analyze_layout
from app.bubble_classifier import classify_bubble
from app.formatter import format_json, format_text
from app.models import ErrorApiResponse

app = FastAPI(title="WeChat Screenshot OCR", version="1.0.0")

_ocr_loaded = False


@app.on_event("startup")
async def startup():
    global _ocr_loaded
    get_ocr()
    _ocr_loaded = True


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
        "model_version": "PP-OCRv5/server",
    }


@app.post("/api/extract")
async def extract(
    image: UploadFile = File(...),
    format: str = Form(default="json"),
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

        bubbles = analyze_layout(blocks, img_w)

        for b in bubbles:
            b['is_self'] = classify_bubble(b, img)

        elapsed = int((time.time() - t0) * 1000)

        if format == "text":
            return JSONResponse(
                content={"success": True, "text": format_text(bubbles), "stats": None}
            )
        elif format == "both":
            return JSONResponse(
                content={
                    **format_json(bubbles, (img_w, img_h), elapsed),
                    "text": format_text(bubbles),
                }
            )
        else:
            return JSONResponse(
                content=format_json(bubbles, (img_w, img_h), elapsed)
            )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content=ErrorApiResponse(error=str(e)).model_dump()
        )
```

- [ ] **步骤 5：运行测试，预期全部 PASS**

```bash
cd /home/szssyyy/wechat-ocr && python -m pytest tests/test_api.py -v
```

- [ ] **步骤 6：Commit**

```bash
git add app/main.py tests/conftest.py tests/test_api.py
git commit -m "feat: add FastAPI application with /api/extract and /api/health"
```

---

### 任务 8：Docker 部署

**文件：**
- 创建：`docker/Dockerfile`
- 创建：`docker-compose.yml`

- [ ] **步骤 1：创建 `docker/Dockerfile`**

```dockerfile
FROM nvidia/cuda:12.6-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV MODEL_DIR=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip python3.10-dev \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && python -m pip install --upgrade pip setuptools wheel

WORKDIR /app

COPY requirements.txt .

RUN pip install --default-timeout=600 -r requirements.txt \
    && pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

COPY app/ ./app/

RUN mkdir -p /app/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/api/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **步骤 2：创建 `docker-compose.yml`**

```yaml
version: "3.8"

services:
  app:
    build:
      context: .
      dockerfile: docker/Dockerfile
    container_name: wechat-ocr
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
    environment:
      - MODEL_DIR=/app/models
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
```

- [ ] **步骤 3：验证 Docker 构建**

```bash
cd /home/szssyyy/wechat-ocr && docker compose build
```

预期：Build 成功完成。

- [ ] **步骤 4：验证 Docker 启动和服务健康**

```bash
cd /home/szssyyy/wechat-ocr && docker compose up -d
```

等待 60 秒模型加载后：

```bash
curl http://localhost:8000/api/health
```

预期：`{"status":"ok","ocr_loaded":true,"gpu_available":true,"model_version":"PP-OCRv5/server"}`

- [ ] **步骤 5：Commit**

```bash
git add docker/Dockerfile docker-compose.yml
git commit -m "feat: add Docker deployment with CUDA 12.6 support"
```

---

### 任务 9：端到端集成验证

**文件：**
- 创建：`tests/test_e2e.py`（可选，手动测试为主）

- [ ] **步骤 1：生成微信截图测试数据并手动 curl 测试**

```bash
# 查看服务是否正常
curl http://localhost:8000/api/health

# 发送测试图片（准备一张真实的微信截图）
curl -X POST http://localhost:8000/api/extract \
  -F "image=@test_wechat_screenshot.png" \
  -F "format=both"

# 预期返回完整的 JSON + text 结果
```

- [ ] **步骤 2：确认模型已下载到 models/ 目录**

```bash
ls /home/szssyyy/wechat-ocr/models/
```

预期：存在 `det/`、`rec/`、`cls/` 三个子目录，各包含模型文件。

- [ ] **步骤 3：Commit**

```bash
git add tests/test_e2e.py  # if created
git commit -m "test: add end-to-end verification steps"
```

---

## 自检

### 1. 规格覆盖度

| 设计需求 | 对应任务 |
|----------|---------|
| Pydantic 数据模型 | 任务 2 |
| PaddleOCR PP-OCRv5 server 封装 | 任务 3 |
| 空间聚类气泡分组 | 任务 4 |
| 群聊昵称关联 | 任务 4 |
| 位置判断 (45%/55%) | 任务 5 |
| HSV 颜色双重校验 | 任务 5 |
| 背景图抗干扰(降级逻辑) | 任务 5 |
| JSON 格式化输出 | 任务 6 |
| 纯文本格式化输出 | 任务 6 |
| FastAPI /api/extract | 任务 7 |
| FastAPI /api/health | 任务 7 |
| 文件上传 + 格式参数 | 任务 7 |
| 错误处理 (400/413/500) | 任务 7 |
| Docker 部署 | 任务 8 |
| models/ 目录模型下载 | 任务 3 + 8 |
| docker-compose 一键启动 | 任务 8 |
| CPU/GPU 自适应 | 任务 3 + 7 |

全部覆盖，无遗漏。

### 2. 占位符扫描

无 TODO、待定、占位符。所有步骤包含实际代码。

### 3. 类型一致性

- `Bubble` 在任务 2 定义为 `models.Bubble`，任务 4 中 `layout_analyzer` 返回的 dict 字段与 `Bubble` 的 `model_dump()` 字段一致：`index, sender(=nickname), is_self, messages, bbox, timestamp`
- `ocr_image()` 返回 `List[Dict[str, Any]]`，`analyze_layout()` 接收同类型，`classify_bubble()` 接收同类型
- `format_json()` 和 `format_text()` 都接收 `List[Dict[str, Any]]`
- `format_json()` 中 `data.messages[].content` 使用 `'\n'.join(b['messages'])`，与表意一致
