from typing import List, Dict, Any, Tuple


def format_json(
    messages: List[Dict[str, Any]],
    image_size: Tuple[int, int],
    elapsed_ms: int,
) -> Dict[str, Any]:
    total = len(messages)
    self_count = sum(1 for m in messages if m.get('is_self'))
    other_count = total - self_count

    output = []
    for m in messages:
        output.append({
            'index': m.get('index', 0),
            'sender': m.get('sender'),
            'is_self': m.get('is_self', False),
            'content': m['content'],
            'timestamp': m.get('timestamp'),
        })

    return {
        'success': True,
        'data': {
            'image_size': list(image_size),
            'messages': output,
        },
        'stats': {
            'total': total,
            'self_count': self_count,
            'other_count': other_count,
            'elapsed_ms': elapsed_ms,
        },
    }


def format_text(messages: List[Dict[str, Any]]) -> str:
    lines = []
    for m in messages:
        sender = m.get('sender') or ('我' if m.get('is_self') else '对方')
        content = m['content']
        ts = m.get('timestamp')
        if ts:
            lines.append(f"[{ts}] {sender}: {content}")
        else:
            lines.append(f"{sender}: {content}")
    return '\n'.join(lines)
