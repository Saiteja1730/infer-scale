import json

from app.inference.sse import format_comment, format_sse


def test_sse_event_has_event_name_data_and_blank_line():
    frame = format_sse("delta", {"text": "hi"})
    assert frame.startswith("event: delta\ndata: ")
    assert frame.endswith("\n\n")


def test_sse_payload_is_valid_json_on_one_line():
    frame = format_sse("delta", {"text": "line1\nline2"})
    data = frame.split("data: ", 1)[1].strip()
    assert json.loads(data)["text"] == "line1\nline2"
    assert "\n\n" not in data


def test_comment_frame_for_keepalive():
    assert format_comment() == ": keep-alive\n\n"
