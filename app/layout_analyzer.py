"""
Layout analyzer v4: bubble color detection from original image.
"""
import re
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2

_UI_NOISE = {'微信', '通讯录', '发现', '我', '备注', '标签', '更多', '发消息',
             '音视频通话', '新消息', '返回', '关闭', '完成', '取消', '编辑', '设置'}

_DEFAULT_Y_GAP_MULT = 1.6

# Bubble expansion padding
_BUBBLE_PAD_X = 18
_BUBBLE_PAD_Y = 12

# HSV thresholds for green bubble
_GREEN_H_MIN, _GREEN_H_MAX = 35, 95
_GREEN_S_MIN = 35
_GREEN_V_MIN = 120

# HSV thresholds for white bubble
_WHITE_S_MAX = 25
_WHITE_V_MIN = 180

# Text pixel black threshold (ignore dark pixels)
_TEXT_V_MAX = 80

# Decision thresholds
_GREEN_RATIO_MIN = 0.10   # at least 10% green to call it green
_WHITE_RATIO_MIN = 0.10   # at least 10% white to call it white
_COLOR_RATIO_DIFF = 2.0   # green must be 2x white (or vice versa) to decide


def analyze_layout(
    blocks: List[Dict[str, Any]],
    img_width: int,
    img_height: int,
    img: Optional[np.ndarray] = None,
    debug: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not blocks:
        return [], _empty_debug() if debug else {}

    raw_blocks = [dict(b) for b in blocks]

    top_boundary, bot_boundary = _detect_chat_roi(blocks, img_height)
    filtered_region = [
        b for b in blocks
        if top_boundary <= b['box'][1] and b['box'][5] <= bot_boundary
    ]

    filtered = []
    noise_reasons = {}
    for b in filtered_region:
        reason = _classify_noise(b, img_width, img_height, top_boundary, bot_boundary)
        if reason:
            noise_reasons[id(b)] = reason
        else:
            filtered.append(b)

    clusters, median_h = _cluster_messages(filtered, img_width)
    y_gap_threshold = median_h * _DEFAULT_Y_GAP_MULT if median_h else 30

    classify_reasons = {}
    for c in clusters:
        reason = _classify_cluster_full(c, img_width, img, debug=debug)
        c['is_self'] = reason['is_self']
        classify_reasons[c['cid']] = reason

    messages = []
    for c in clusters:
        content = _merge_cluster_blocks(c)
        if not content:
            continue
        msg = {
            'content': content,
            'is_self': c['is_self'],
            'sender': None,
            'timestamp': None,
            '_y_min': c['bbox'][1],
        }
        messages.append(msg)

    messages.sort(key=lambda m: m['_y_min'])
    for i, m in enumerate(messages):
        m['index'] = i + 1
        m.pop('_y_min', None)

    if debug:
        return messages, {
            'raw_ocr_boxes': raw_blocks,
            'filtered_boxes': [
                {**b, 'noise_reason': noise_reasons.get(id(b))}
                for b in filtered_region
            ],
            'removed_boxes': [
                {'text': b['text'], 'box': b['box'], 'reason': noise_reasons.get(id(b), 'outside_roi')}
                for b in blocks if b not in filtered_region
            ],
            'clusters': [
                {
                    'cluster_id': c['cid'],
                    'bbox': list(c['bbox']),
                    'is_self': c['is_self'],
                    'blocks': [{'text': b['text'], 'box': b['box']} for b in c['blocks']],
                    **classify_reasons.get(c['cid'], {}),
                    'y_gap_threshold': y_gap_threshold,
                }
                for c in clusters
            ],
        }
    return messages, {}


def _empty_debug():
    return {'raw_ocr_boxes': [], 'filtered_boxes': [], 'removed_boxes': [], 'clusters': []}


def _detect_chat_roi(blocks, img_h):
    ys = sorted([b['box'][1] for b in blocks])

    top_gap_y = img_h * 0.05
    for y in ys:
        if y > img_h * 0.30:
            break
        if y > img_h * 0.05:
            top_gap_y = max(top_gap_y, y)
    top_boundary = max(img_h * 0.04, top_gap_y - 10)
    top_boundary = min(top_boundary, img_h * 0.15)
    kept = sum(1 for b in blocks if b['box'][1] >= top_boundary)
    if kept < len(blocks) * 0.5:
        top_boundary = img_h * 0.04

    bottom_boundary = img_h * 0.97
    if len(ys) >= 3:
        bottom_candidates = [b for b in blocks if b['box'][5] > img_h * 0.85]
        chat_candidates = [b for b in blocks if img_h * 0.30 <= b['box'][5] <= img_h * 0.92]
        if bottom_candidates and chat_candidates:
            last_chat_y = max(b['box'][5] for b in chat_candidates)
            bot_min_y = min(b['box'][1] for b in bottom_candidates)
            gap_bottom = bot_min_y - last_chat_y
            if gap_bottom > img_h * 0.06:
                bottom_boundary = last_chat_y + gap_bottom * 0.25

    return top_boundary, bottom_boundary


def _classify_noise(block, img_w, img_h, top_boundary, bot_boundary) -> Optional[str]:
    box = block['box']
    w = abs(box[4] - box[0])
    h = abs(box[5] - box[1])
    area = w * h
    text = block['text'].strip()

    if area < 80 and w < 15 and len(text) <= 1 and not _is_chinese(text):
        return 'tiny_bbox'
    if text in _UI_NOISE and box[1] < top_boundary + 20:
        return 'ui_keyword'
    return None


def _is_chinese(text):
    return any('\u4e00' <= c <= '\u9fff' for c in text)


def _cluster_messages(blocks, img_w):
    if not blocks:
        return [], 30

    blocks = sorted(blocks, key=lambda b: b['box'][1])
    heights = [abs(b['box'][5] - b['box'][1]) for b in blocks]
    median_h = sorted(heights)[len(heights) // 2] if heights else 30
    threshold = max(20, median_h * _DEFAULT_Y_GAP_MULT)

    clusters = []
    current = [blocks[0]]
    current_y_max = max(blocks[0]['box'][3], blocks[0]['box'][7])

    for block in blocks[1:]:
        y_min = min(block['box'][1], block['box'][5])
        gap = y_min - current_y_max

        cur_xs = [b['box'][i] for b in current for i in (0, 4)]
        cur_x_min, cur_x_max = min(cur_xs), max(cur_xs)
        new_x1 = min(block['box'][0], block['box'][4])
        new_x2 = max(block['box'][0], block['box'][4])

        x_overlap = max(0, min(cur_x_max, new_x2) - max(cur_x_min, new_x1))
        is_noise = _is_small_noise(block)

        cur_left = cur_x_max < img_w * 0.50
        new_left = new_x2 < img_w * 0.50
        opposite_sides = cur_left != new_left

        if opposite_sides and not is_noise:
            clusters.append(current)
            current = [block]
            current_y_max = max(block['box'][3], block['box'][7])
            continue

        if gap <= threshold * 0.6:
            merge = True
        elif gap <= threshold and x_overlap > 30:
            merge = True
        elif is_noise and gap <= threshold * 1.2:
            merge = True
        else:
            merge = False

        if merge:
            current.append(block)
            current_y_max = max(current_y_max, max(block['box'][3], block['box'][7]))
        else:
            clusters.append(current)
            current = [block]
            current_y_max = max(block['box'][3], block['box'][7])

    if current:
        clusters.append(current)

    result = []
    for cid, group in enumerate(clusters):
        xs = [b['box'][i] for b in group for i in (0, 4)]
        ys = [b['box'][i] for b in group for i in (1, 5)]
        cluster = {
            'cid': cid,
            'blocks': group,
            'bbox': (min(xs), min(ys), max(xs), max(ys)),
            'is_self': False,
        }
        result.append(cluster)
    return result, median_h


def _is_small_noise(block) -> bool:
    text = block['text'].strip()
    if _is_chinese(text):
        return False
    w = abs(block['box'][4] - block['box'][0])
    h = abs(block['box'][5] - block['box'][1])
    return len(text) <= 2 and w < 40 and h < 40


def _estimate_bubble_bbox(cluster_bbox, img_shape):
    """Expand cluster bbox to cover the chat bubble (not just text)."""
    x1, y1, x2, y2 = cluster_bbox
    h, w = img_shape[:2]
    cx = (x1 + x2) / 2
    # Expand more on the "tail side": left for left bubbles, right for right
    if cx > w / 2:
        # Right-side bubble: expand right (tail side)
        bx1 = max(0, x1 - 8)
        by1 = max(0, y1 - _BUBBLE_PAD_Y)
        bx2 = min(w, x2 + _BUBBLE_PAD_X + 8)
        by2 = min(h, y2 + _BUBBLE_PAD_Y)
    else:
        # Left-side bubble: expand left (tail side)
        bx1 = max(0, x1 - _BUBBLE_PAD_X - 8)
        by1 = max(0, y1 - _BUBBLE_PAD_Y)
        bx2 = min(w, x2 + 8)
        by2 = min(h, y2 + _BUBBLE_PAD_Y)

    if bx2 <= bx1 or by2 <= by1:
        return (x1, y1, x2, y2)
    return (bx1, by1, bx2, by2)


def _sample_bubble_color(img, bubble_bbox):
    """Sample bubble background pixels and compute green/white ratios."""
    if img is None:
        return 0.0, 0.0

    x1, y1, x2, y2 = bubble_bbox
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0.0

    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0, 0.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Exclude dark text pixels
    non_text = hsv[:, :, 2] > _TEXT_V_MAX
    total = np.count_nonzero(non_text)
    if total == 0:
        return 0.0, 0.0

    h = hsv[non_text, 0]
    s = hsv[non_text, 1]
    v = hsv[non_text, 2]

    green = np.count_nonzero(
        (h >= _GREEN_H_MIN) & (h <= _GREEN_H_MAX) & (s >= _GREEN_S_MIN) & (v >= _GREEN_V_MIN)
    )
    white = np.count_nonzero(
        (s <= _WHITE_S_MAX) & (v >= _WHITE_V_MIN)
    )

    green_ratio = green / total
    white_ratio = white / total
    return green_ratio, white_ratio


def _classify_cluster_full(cluster, img_w, img=None, debug=False):
    """Full classification: color-first, gap-fallback."""
    x1, _, x2, _ = cluster['bbox']
    center_x = (x1 + x2) / 2
    left_gap = x1
    right_gap = img_w - x2
    width = x2 - x1

    reason = {
        'left_gap': left_gap,
        'right_gap': right_gap,
        'center_ratio': round(center_x / img_w, 3),
        'cluster_width': width,
        'green_ratio': 0.0,
        'white_ratio': 0.0,
        'bubble_bbox': None,
        'color_side': 'unknown',
        'final_is_self': False,
        'reason': '',
    }

    # ---- color detection ----
    if img is not None:
        bubble_bbox = _estimate_bubble_bbox(cluster['bbox'], img.shape)
        reason['bubble_bbox'] = list(bubble_bbox)
        green_ratio, white_ratio = _sample_bubble_color(img, bubble_bbox)
        reason['green_ratio'] = round(green_ratio, 4)
        reason['white_ratio'] = round(white_ratio, 4)

        if green_ratio >= _GREEN_RATIO_MIN and green_ratio > white_ratio * _COLOR_RATIO_DIFF:
            color_side = 'self'
        elif white_ratio >= _WHITE_RATIO_MIN and white_ratio > green_ratio * _COLOR_RATIO_DIFF:
            color_side = 'other'
        else:
            color_side = 'unknown'
        reason['color_side'] = color_side

        if color_side == 'self':
            reason['is_self'] = True
            reason['reason'] = 'color_green_dominant'
            reason['final_is_self'] = True
            return reason
        elif color_side == 'other':
            # Near the bottom: chat background white masks green bubbles.
            # If gap strongly says right-side, override color.
            if (right_gap < left_gap * 0.5 and
                    cluster['bbox'][1] > img.shape[0] * 0.80):
                reason['is_self'] = True
                reason['reason'] = 'gap_right_override_bottom_color'
                reason['final_is_self'] = True
                return reason
            reason['is_self'] = False
            reason['reason'] = 'color_white_dominant'
            reason['final_is_self'] = False
            return reason

    # ---- gap fallback ----
    if right_gap < left_gap * 0.5:
        is_self = True
        how = 'gap_right_clearly_smaller'
    elif left_gap < right_gap * 0.5:
        is_self = False
        how = 'gap_left_clearly_smaller'
    elif center_x / img_w > 0.70:
        is_self = True
        how = 'gap_far_right'
    elif center_x / img_w < 0.30:
        is_self = False
        how = 'gap_far_left'
    else:
        is_self = False
        how = 'gap_ambiguous_default_other'

    reason['is_self'] = is_self
    reason['reason'] = how
    reason['final_is_self'] = is_self
    return reason


def _merge_cluster_blocks(cluster) -> str:
    meaningful = []
    for b in cluster['blocks']:
        text = b['text'].strip()
        if _is_small_noise(b):
            continue
        meaningful.append(text)
    if not meaningful:
        return ''
    return '\n'.join(meaningful)
