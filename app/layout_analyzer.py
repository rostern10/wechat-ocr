"""
Layout analyzer v2: region filtering, noise removal, message-level clustering,
emoji-aware merging, and cluster-level sender classification.
"""
import re
from typing import List, Dict, Any, Tuple

# Top/bottom UI exclusion ratios
_TOP_RATIO = 0.12
_BOTTOM_RATIO = 0.12

# UI keywords to always filter out
_UI_NOISE = {'微信', '通讯录', '发现', '我', '备注', '标签', '更多', '发消息',
             '音视频通话', '新消息', '返回', '关闭', '完成', '取消', '编辑', '设置'}


def analyze_layout(
    blocks: List[Dict[str, Any]],
    img_width: int,
    img_height: int,
    debug: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Returns (messages, debug_info).

    messages: list of dicts with keys {index, content, is_self, sender, timestamp}
    debug_info: raw_ocr_boxes and merged_clusters if debug=True
    """
    if not blocks:
        return [], _empty_debug() if debug else {}

    # Step 1: Filter out top/bottom UI regions
    blocks = _filter_region(blocks, img_height)
    # Step 2: Remove noise (tiny boxes, single chars, UI labels)
    blocks = _filter_noise(blocks, img_width)
    # Step 3: Cluster by Y-proximity into message groups
    clusters = _cluster_messages(blocks)
    # Step 4: Classify each cluster as self/other
    _classify_clusters(clusters, img_width)
    # Step 5: Merge text within each cluster
    messages = _merge_clusters(clusters)
    # Step 6: Sort by Y position for chronological order
    messages.sort(key=lambda m: m['_y_min'] if '_y_min' in m else 0)

    for i, m in enumerate(messages):
        m['index'] = i + 1
        m.pop('_y_min', None)

    if debug:
        return messages, {
            'raw_ocr_boxes': blocks,
            'merged_message_clusters': [
                {
                    'cluster_id': c['cid'],
                    'is_self': c['is_self'],
                    'bbox': c['bbox'],
                    'merged_text': c['merged_text'],
                }
                for c in clusters
            ],
        }
    return messages, {}


def _empty_debug():
    return {'raw_ocr_boxes': [], 'merged_message_clusters': []}


def _filter_region(blocks, img_h):
    top_cut = img_h * _TOP_RATIO
    bot_cut = img_h * (1 - _BOTTOM_RATIO)
    return [b for b in blocks if top_cut <= b['box'][1] <= bot_cut]


def _filter_noise(blocks, img_w):
    result = []
    for b in blocks:
        box = b['box']
        y1, y3 = box[1], box[5]
        x1, x3 = box[0], box[4]
        w = abs(x3 - x1)
        h = abs(y3 - y1)
        area = w * h
        text = b['text'].strip()

        # Tiny box (< 100px area)
        if area < 100:
            continue
        # Pure single character noise
        if len(text) <= 1 and not _is_chinese(text):
            if text in '(){}[]<>!?.,;:""\'\'`~@#$%^&*-+=/\\|_':
                continue
            if text.isdigit() and w < 30:
                continue
            if text.isalpha() and w < 30:
                continue
        # UI keywords
        if text in _UI_NOISE:
            continue
        # Long brand names / timestamps at very top even after region filter
        if y1 < 100 and len(text) > 3 and not any('\u4e00' <= c <= '\u9fff' for c in text):
            continue

        result.append(b)
    return result


def _is_chinese(text):
    return any('\u4e00' <= c <= '\u9fff' for c in text)


def _is_emoji_noise(block):
    """Detect emoji fragments that OCR misreads as noise chars (R, ), etc)."""
    text = block['text'].strip()
    if _is_chinese(text):
        return False
    w = abs(block['box'][4] - block['box'][0])
    h = abs(block['box'][5] - block['box'][1])
    # Single small character that's not CJK
    if len(text) <= 2 and w < 40 and h < 40:
        return True
    return False


def _cluster_messages(blocks):
    """Group OCR boxes into message-level clusters by Y proximity."""
    if not blocks:
        return []

    # Sort by Y position
    blocks = sorted(blocks, key=lambda b: b['box'][1])

    clusters = []
    current_blocks = [blocks[0]]
    current_y_max = max(blocks[0]['box'][1], blocks[0]['box'][5])

    for block in blocks[1:]:
        y_min = min(block['box'][1], block['box'][5])
        gap = y_min - current_y_max

        # Merge if within 30px vertically (wide tolerance for emoji gaps)
        if gap <= 30:
            current_blocks.append(block)
            current_y_max = max(current_y_max, max(block['box'][3], block['box'][7]))
        else:
            clusters.append(current_blocks)
            current_blocks = [block]
            current_y_max = max(block['box'][3], block['box'][7])

    if current_blocks:
        clusters.append(current_blocks)

    # Build cluster dicts with bbox
    result = []
    for cid, group in enumerate(clusters):
        xs = [b['box'][i] for b in group for i in (0, 4)]
        ys = [b['box'][i] for b in group for i in (1, 5)]
        cluster = {
            'cid': cid,
            'blocks': group,
            'bbox': (min(xs), min(ys), max(xs), max(ys)),
            'is_self': False,
            'merged_text': '',
        }
        result.append(cluster)
    return result


def _classify_clusters(clusters, img_w):
    for c in clusters:
        x1, _, x2, _ = c['bbox']
        x_center = (x1 + x2) / 2
        ratio = x_center / img_w
        c['is_self'] = ratio > 0.50


def _merge_clusters(clusters):
    messages = []
    for c in clusters:
        # Filter out noise blocks within the cluster (emoji artifacts like 'R', ')', etc.)
        meaningful = []
        for b in c['blocks']:
            text = b['text'].strip()
            # Skip emoji noise: single/double non-CJK chars with small width
            if _is_emoji_noise(b):
                continue
            meaningful.append(text)

        if not meaningful:
            continue

        # Join all meaningful text blocks in natural reading order
        content = '\n'.join(meaningful)

        msg = {
            'content': content,
            'is_self': c['is_self'],
            'sender': None,
            'timestamp': None,
            '_y_min': c['bbox'][1],
        }
        messages.append(msg)
    return messages
