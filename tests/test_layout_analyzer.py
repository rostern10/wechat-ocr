from app.layout_analyzer import analyze_layout


def make_block(text, x1, y1, x2, y2, score=0.99):
    box = [x1, y1, x2, y1, x2, y2, x1, y2]
    return {'text': text, 'box': box, 'score': score}


def test_single_bubble():
    blocks = [make_block("你好世界", 60, 200, 420, 260)]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 1
    assert result[0]['messages'] == ["你好世界"]


def test_two_separate_bubbles():
    blocks = [
        make_block("对方消息", 60, 200, 400, 260),
        make_block("我的消息", 500, 350, 900, 410),
    ]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 2
    assert result[0]['messages'] == ["对方消息"]
    assert result[1]['messages'] == ["我的消息"]


def test_multiline_message_merged():
    blocks = [
        make_block("第一行文字", 60, 200, 300, 230),
        make_block("第二行文字", 60, 235, 300, 265),
    ]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 1
    assert result[0]['messages'] == ["第一行文字", "第二行文字"]


def test_nickname_associated():
    blocks = [
        make_block("张三", 60, 170, 140, 195),
        make_block("明天几点见？", 60, 200, 420, 260),
    ]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 1
    assert result[0]['nickname'] == "张三"
    assert result[0]['messages'] == ["明天几点见？"]


def test_timestamp_associated():
    blocks = [
        make_block("明天见", 60, 200, 300, 260),
        make_block("14:30", 60, 265, 120, 285),
    ]
    result = analyze_layout(blocks, img_width=1080)
    assert len(result) == 1
    assert result[0]['messages'] == ["明天见"]
    assert result[0]['timestamp'] == "14:30"


def test_empty_blocks():
    result = analyze_layout([], img_width=1080)
    assert result == []
