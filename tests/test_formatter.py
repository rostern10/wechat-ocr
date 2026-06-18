from app.formatter import format_json, format_text


def make_message(index=1, sender=None, is_self=False, content='你好', timestamp=None):
    return {
        'index': index,
        'sender': sender,
        'is_self': is_self,
        'content': content,
        'timestamp': timestamp,
    }


def test_format_json_single():
    messages = [make_message()]
    result = format_json(messages, (1080, 1920), 500)
    assert result['success'] is True
    assert result['data']['image_size'] == [1080, 1920]
    assert len(result['data']['messages']) == 1
    assert result['data']['messages'][0]['content'] == '你好'
    assert result['stats']['total'] == 1


def test_format_json_multiple():
    messages = [
        make_message(1, sender="张三", is_self=False, content='你好呀'),
        make_message(2, is_self=True, content='你好最近怎样'),
    ]
    result = format_json(messages, (1080, 1920), 300)
    assert len(result['data']['messages']) == 2
    assert result['stats']['self_count'] == 1
    assert result['stats']['other_count'] == 1


def test_format_text_basic():
    messages = [
        make_message(1, sender="张三", is_self=False, content='明天见'),
        make_message(2, is_self=True, content='好的', timestamp='15:00'),
    ]
    text = format_text(messages)
    assert '张三: 明天见' in text
    assert '[15:00] 我: 好的' in text


def test_format_text_no_sender():
    messages = [make_message(is_self=False)]
    text = format_text(messages)
    assert '对方: 你好' in text


def test_format_text_no_timestamp():
    messages = [make_message(is_self=True, content='好的')]
    text = format_text(messages)
    assert text == '我: 好的'
