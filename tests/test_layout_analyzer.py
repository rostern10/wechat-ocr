from app.layout_analyzer import analyze_layout, _filter_region, _filter_noise, _cluster_messages


def make_block(text, x1, y1, x2, y2, score=0.99):
    return {'text': text, 'box': [x1, y1, x2, y1, x2, y2, x1, y2], 'score': score}


def test_region_filter_removes_top_and_bottom():
    blocks = [
        make_block("顶部UI", 100, 10, 200, 30),
        make_block("聊天内容", 100, 500, 300, 530),
        make_block("底部输入", 100, 1900, 200, 1920),
    ]
    filtered = _filter_region(blocks, 2000)
    texts = [b['text'] for b in filtered]
    assert '顶部UI' not in texts
    assert '底部输入' not in texts
    assert '聊天内容' in texts


def test_noise_filter_removes_single_chars():
    blocks = [
        make_block("R", 100, 500, 120, 520),
        make_block(")", 100, 550, 120, 570),
        make_block("你好", 100, 600, 200, 630),
        make_block("1", 50, 200, 70, 215),
    ]
    filtered = _filter_noise(blocks, 1080)
    texts = [b['text'] for b in filtered]
    assert '你好' in texts
    assert 'R' not in texts
    assert ')' not in texts
    assert '1' not in texts  # single digit, small width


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
    """Emoji noise like 'R' ')' between text should not split message."""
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


def test_cluster_classification():
    """Right-side cluster should be is_self=True."""
    blocks = [make_block("我的回复", 700, 500, 950, 560)]
    result, _ = analyze_layout(blocks, 1080, 2000)
    assert result[0]['is_self'] is True

    blocks2 = [make_block("对方", 60, 500, 200, 560)]
    result2, _ = analyze_layout(blocks2, 1080, 2000)
    assert result2[0]['is_self'] is False
