# 微信截图 OCR 解析服务 — 设计方案

> **目标**：从微信聊天截图（单人/群聊）中提取对话，区分自己与他人发送的消息，支持背景图场景，输出 JSON 和纯文本格式。

> **技术栈**：Python 3.10+ / PaddleOCR PP-OCRv5 服务器版 / OpenCV / FastAPI / uvicorn

---

## 一、整体架构

```
┌─────────────────────────────────────────────────────────┐
│                     FastAPI (app.py)                     │
│  POST /api/extract   ← 上传截图                          │
│  GET  /api/health    ← 健康检查                          │
└──────────┬──────────────────────────────────────────────┘
           │
┌──────────▼──────────────────────────────────────────────┐
│                   Service Layer                          │
│                                                          │
│  ocr_engine.py         PaddleOCR 推理引擎封装            │
│                         (检测 + 识别 + 方向校正模型)     │
│  layout_analyzer.py    空间聚类 → 气泡分组 + 昵称关联    │
│  bubble_classifier.py  位置 + HSV 颜色双重校验身份判断   │
│  formatter.py          JSON / 纯文本格式化               │
│  models.py             Pydantic 数据模型                 │
└──────────┬──────────────────────────────────────────────┘
           │
┌──────────▼──────────────────────────────────────────────┐
│                    Dependencies                          │
│  paddleocr  |  opencv-python  |  numpy  |  fastapi      │
└─────────────────────────────────────────────────────────┘
```

### 文件职责

| 文件 | 职责 |
|------|------|
| `app.py` | FastAPI 入口，路由注册，文件上传处理，CORS |
| `ocr_engine.py` | PaddleOCR 单例初始化（PP-OCRv5 server），单图识别，返回 `[(text, box, score), ...]` |
| `layout_analyzer.py` | 文本框空间聚类成气泡，Y 轴近邻关联群聊昵称，推断消息时间戳 |
| `bubble_classifier.py` | 对每个气泡做位置分级 + HSV 颜色直方图分析，输出 `is_self: bool` |
| `formatter.py` | 将 `List[Bubble]` 转为 JSON 响应体和对话文本 |
| `models.py` | Pydantic models：`Bubble`, `ExtractResponse`, `HealthResponse` |

---

## 二、需要下载的模型

| 组件 | 模型 | 大小 | 说明 |
|------|------|------|------|
| 文本检测 | PP-OCRv5 server 检测模型 | ~150MB | 找出图中所有文字区域坐标 |
| 文字识别 | PP-OCRv5 server 识别模型 | ~100MB | 将文字区域图像转为文字 |
| 方向分类 | PP-OCRv5 方向分类器 | ~1MB | 校正倒置/旋转的文字 |

三个模型在 `pip install paddleocr` 后首次运行 `PaddleOCR(lang='ch', ocr_version='PP-OCRv5')` 时自动下载到 `~/.paddleocr/`。

以下组件**不依赖模型**，纯算法：
- 气泡分组（空间聚类）
- 身份判断（位置 + 颜色）
- 格式转换

### 显存需求

| 模式 | 显存占用 | 单图耗时 | 推荐卡 |
|------|---------|---------|--------|
| GPU (FP32) | ~3-4GB | 0.3-0.8s | T4, A10, 4090 |
| GPU (FP16) | ~2GB | 0.2-0.5s | T4, A10, 4090 |
| CPU | 0 | 2-4s | 任何 4 核+服务器 |

---

## 三、核心流程

```
截图上传 → PaddleOCR识别 → 空间聚类成气泡 → 昵称关联(群聊) → 身份判断 → 格式化输出
```

### Step 1: OCR 识别

输入一张截图，PaddleOCR 返回所有文字块列表：

```python
[
  {"text": "明天几点见？",  "box": [60, 200, 420, 200, 420, 260, 60, 260], "score": 0.99},
  {"text": "三点吧",        "box": [500, 280, 900, 280, 900, 340, 500, 340], "score": 0.98},
  {"text": "张三",         "box": [62, 170, 140, 170, 140, 195, 62, 195], "score": 0.95},
  ...
]
```

- `box` = 四角坐标 `[x1,y1, x2,y2, x3,y3, x4,y4]`（顺时针，左上起）
- 包含：昵称、消息正文、时间戳、系统消息等全部可识别文字

### Step 2: 空间聚类 → 气泡分组

**规则1 — 正文聚类**：
同一行上 X 轴间距小于 30px 的文本框合并为一条消息（处理换行/折行）。

**规则2 — 昵称关联**：
在正文上方 5~30px 范围内的小字号文字，视为该气泡的发送者昵称（仅群聊场景出现）。

输出气泡单元：

```python
Bubble(
  id=1,
  nickname="张三",           # 可能为 None（单人聊天）
  messages=["明天几点见？"],  # 合并后的正文行
  bbox=(60, 170, 420, 260),  # 气泡整体包围盒
  timestamp="14:30"          # 关联的时间文字
)
```

### Step 3: 身份判断（位置 + 颜色双重校验）

**位置判断（主）**：
```
bbox 水平中心 < 图片宽度的 45%  → 对方发的
bbox 水平中心 > 图片宽度的 55%  → 自己发的
45%~55% 之间的灰色带             → 进入颜色判断
```

**颜色判断（辅，在位置不确定时启用）**：
1. 取气泡 bbox 内部像素，用大津法分离前景（文字）和背景（气泡色）
2. 统计背景区域 HSV 直方图，找主色调
3. 判断规则：
   - H ∈ [60, 180] 且 S > 30 → **绿色** → 自己发的
   - V > 200 且 S < 20 → **白色/浅灰** → 对方发的
   - 主色占比 < 30%（背景图干扰严重、截图压缩失真）→ **降级回位置判断**

**背景图抗干扰**：气泡是不透明实心填充，采样点落在气泡内部即不受背景图影响。颜色直方图会筛掉位置降级场景中被背景图污染的样本。

### Step 4: 格式化输出

#### JSON

```json
{
  "success": true,
  "data": {
    "image_size": [1125, 2436],
    "messages": [
      {
        "index": 1,
        "sender": "张三",
        "is_self": false,
        "content": "明天几点见？",
        "timestamp": "14:30"
      },
      {
        "index": 2,
        "sender": null,
        "is_self": true,
        "content": "三点吧",
        "timestamp": "14:31"
      }
    ]
  },
  "stats": {
    "total": 2,
    "self_count": 1,
    "other_count": 1,
    "elapsed_ms": 520
  }
}
```

#### 纯文本

```
[14:30] 张三: 明天几点见？
[14:31] 我: 三点吧
```

---

## 四、API 设计

### POST /api/extract

```
Content-Type: multipart/form-data

参数:
  image  File (必填) 微信截图，支持 jpg/png/webp
  format str  (可选) "json" | "text" | "both"，默认 "json"

返回:
  200:
    {
      "success": true,
      "data": { ... },      # format=json/both 时包含
      "text": "对话内容",    # format=text/both 时包含
      "stats": { ... }
    }
  400: {"success": false, "error": "不支持的文件格式"}
  413: {"success": false, "error": "图片过大（上限 20MB）"}
  500: {"success": false, "error": "OCR 引擎异常"}
```

### GET /api/health

```json
{
  "status": "ok",
  "ocr_loaded": true,
  "gpu_available": true,
  "model_version": "PP-OCRv5/server"
}
```

### 并发策略

- PaddleOCR 实例为全局单例，首次请求前预加载
- FastAPI 默认 async 不做排队，OCR 调用在线程池中执行（`run_in_executor`）
- 不做批量接口。单张循环即可满足需求

---

## 五、不做的

- 不处理系统消息（"XXX 已加入群聊"等）—这些文字也 OCR 出来，但不做语义分类
- 不处理图片/视频/语音气泡——只提取能 OCR 的文字
- 不处理非标准截图（长图滚动拼接、微信多开的特殊 UI）
- 不做消息时间顺序排序——按气泡 Y 坐标自然排序，不做时间文本解析
- 不支持多图片合并——每张截图独立处理
