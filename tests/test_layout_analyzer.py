from app.layout_analyzer import analyze_layout, _is_chinese, _is_small_noise


def make_block(text, x1, y1, x2, y2, score=0.99):
    return {'text': text, 'box': [x1, y1, x2, y1, x2, y2, x1, y2], 'score': score}


def test_single_bubble():
    blocks = [make_block("你好世界", 60, 500, 420, 560)]
    result, _ = analyze_layout(blocks, 1080, 2000)
    assert len(result) == 1
    assert result[0]['content'] == '你好世界'


def test_two_separate_bubbles():
    blocks = [
        make_block("对方消息", 60, 500, 400, 560),
        make_block("我的消息", 500, 800, 900, 860),
    ]
    result, _ = analyze_layout(blocks, 1080, 2000)
    assert len(result) == 2
    assert result[0]['content'] == '对方消息'
    assert result[0]['is_self'] is False
    assert result[1]['content'] == '我的消息'
    assert result[1]['is_self'] is True


def test_multiline_merged():
    blocks = [
        make_block("第一行", 60, 500, 300, 530),
        make_block("第二行", 60, 535, 300, 565),
    ]
    result, _ = analyze_layout(blocks, 1080, 2000)
    assert len(result) == 1
    assert result[0]['content'] == '第一行\n第二行'


def test_emoji_not_splitting():
    blocks = [
        make_block("如果有这种担心的话", 60, 500, 350, 535),
        make_block("R", 80, 540, 100, 560),
        make_block("建议您可以", 60, 565, 300, 595),
    ]
    result, _ = analyze_layout(blocks, 1080, 2000)
    assert len(result) == 1
    assert '如果有这种担心的话' in result[0]['content']
    assert '建议您可以' in result[0]['content']
    assert 'R' not in result[0]['content']


def test_empty_blocks():
    result, _ = analyze_layout([], 1080, 2000)
    assert result == []


def test_cluster_classification_left():
    blocks = [make_block("对方", 60, 500, 200, 560)]
    result, _ = analyze_layout(blocks, 1080, 2000)
    assert result[0]['is_self'] is False


def test_cluster_classification_right():
    blocks = [make_block("我的回复", 750, 500, 1000, 560)]
    result, _ = analyze_layout(blocks, 1080, 2000)
    assert result[0]['is_self'] is True


def test_single_letter_not_deleted():
    """Single letter 'OK' or 'S' should survive if not tiny."""
    blocks = [make_block("OK", 60, 500, 120, 540)]
    result, _ = analyze_layout(blocks, 1080, 2000)
    assert len(result) >= 1
    assert result[0]['content'] == 'OK'


def test_chinese_digit_not_deleted():
    """A Chinese message that's just a number should survive."""
    blocks = [make_block("我", 60, 500, 100, 540)]
    result, _ = analyze_layout(blocks, 1080, 2000)
    assert len(result) >= 1
    assert result[0]['content'] == '我'


def test_is_small_noise():
    assert _is_small_noise(make_block("R", 80, 500, 100, 520)) is True
    assert _is_small_noise(make_block(")", 80, 500, 100, 520)) is True
    assert _is_small_noise(make_block("OK", 80, 500, 115, 535)) is True
    assert _is_small_noise(make_block("你好", 80, 500, 180, 540)) is False
