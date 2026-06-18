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
