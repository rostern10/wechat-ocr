# 微信截图 OCR 解析器

一个面向微信聊天截图的本地 OCR 服务。项目使用 PaddleOCR 识别中文与英文文本，并通过版面分析将识别结果整理为按时间顺序排列的聊天消息。

## 功能

- 支持 PNG、JPEG、JPG 与 WebP 图片上传。
- 基于 PaddleOCR 的本地文字识别，不依赖第三方大模型 API。
- 自动过滤部分微信界面噪声，并按聊天气泡聚合文本。
- 通过气泡颜色和位置判断消息是否由当前用户发送。
- 提供 JSON、纯文本和调试信息三种结果格式。

## 架构

```text
聊天截图 → PaddleOCR → 文本块与坐标 → 版面分析 → 消息聚合 → JSON / 文本结果
```

服务入口为 `app/main.py`，OCR 初始化与识别位于 `app/ocr_engine.py`，微信聊天界面分析逻辑位于 `app/layout_analyzer.py`。

## 环境要求

- Docker 与 Docker Compose。
- NVIDIA GPU、驱动及 NVIDIA Container Toolkit。
- 可用的 CUDA 12.6 运行环境。

首次启动时，PaddleOCR 可能下载或初始化模型，耗时取决于网络和本地缓存状态。

## 快速开始

在项目目录执行：

```bash
docker compose up --build -d
```

服务启动后访问：

- Web 页面：`http://localhost:8000/`
- 健康检查：`http://localhost:8000/api/health`

查看日志或停止服务：

```bash
make logs
make down
```

## 调用接口

### 健康检查

```bash
curl http://localhost:8000/api/health
```

成功时会返回 OCR 是否完成初始化、GPU 可用性和模型版本。

### 解析截图

```bash
curl -X POST http://localhost:8000/api/extract \
  -F "image=@chat.png" \
  -F "format=json"
```

`format` 可选值如下：

| 值 | 说明 |
| --- | --- |
| `json` | 默认值，返回结构化消息和统计信息。 |
| `text` | 返回合并后的纯文本。 |
| `both` | 同时返回 JSON 数据和纯文本。 |

可追加查询参数 `debug=true` 获取文本块、过滤结果和消息聚类的调试信息：

```bash
curl -X POST "http://localhost:8000/api/extract?debug=true" \
  -F "image=@chat.png" \
  -F "format=both"
```

上传文件仅接受 PNG、JPEG、JPG 或 WebP，大小上限为 20 MB。

## 测试

容器启动后执行：

```bash
make test
```

测试用例位于 `tests/`，覆盖 API、OCR 引擎、消息气泡分类、格式化和数据模型。

## 目录说明

```text
app/       FastAPI 服务、OCR 与版面分析逻辑
static/    浏览器上传页面
docker/    服务镜像构建文件
tests/     pytest 测试用例
```

## 安全与隐私

项目不配置 DeepSeek、OpenAI 或其他外部大模型 API。截图仅在本地服务中处理；如部署在共享服务器，请结合实际场景配置访问控制、日志保留策略和数据清理规则。
