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
            'sender': b.get('sender'),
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
        sender = b.get('sender') or ('我' if b.get('is_self') else '对方')
        content = '\n'.join(b['messages'])
        ts = b.get('timestamp')
        if ts:
            lines.append(f"[{ts}] {sender}: {content}")
        else:
            lines.append(f"{sender}: {content}")
    return '\n'.join(lines)
