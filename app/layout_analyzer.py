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

        is_nickname = (h <= 25 and w < 120)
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

        if y_gap < 10 and (not current['messages'] or _x_near(current, x_min, x_max)):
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
        'messages': [] if is_nickname else [block['text']],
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
