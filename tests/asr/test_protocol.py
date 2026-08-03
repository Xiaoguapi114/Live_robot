import pytest

from web_bot.asr.protocol import (
    MAX_LINE_BYTES,
    ProtocolError,
    decode_message,
    encode_message,
    make_message,
    redact_sensitive,
)


def test_protocol_round_trip_uses_one_utf8_json_line():
    message = make_message("status", {"state": "running", "message": "监听中"})

    encoded = encode_message(message)

    assert encoded.endswith(b"\n")
    assert encoded.count(b"\n") == 1
    assert decode_message(encoded) == message


def test_encode_escapes_embedded_newlines_into_one_ndjson_record():
    message = make_message("status", {"message": "first\nsecond"})

    encoded = encode_message(message)

    assert encoded.count(b"\n") == 1
    assert b"first\\nsecond" in encoded
    assert decode_message(encoded) == message


def test_decode_rejects_wrong_version():
    with pytest.raises(ProtocolError) as exc:
        decode_message(b'{"version":2,"type":"status","data":{}}\n')

    assert exc.value.code == "unsupported_version"


@pytest.mark.parametrize(
    ("line", "code"),
    [
        (b"{not json}\n", "invalid_json"),
        (b"\n", "invalid_json"),
        (b"[]\n", "invalid_message"),
        (b'{"version":1,"data":{}}\n', "invalid_type"),
        (b'{"version":1,"type":"   ","data":{}}\n', "invalid_type"),
        (b'{"version":1,"type":"status","data":[]}\n', "invalid_data"),
    ],
)
def test_decode_rejects_invalid_message_shapes(line, code):
    with pytest.raises(ProtocolError) as exc:
        decode_message(line)

    assert exc.value.code == code


def test_decode_rejects_line_larger_than_maximum_before_parsing():
    line = b"{" + b"x" * MAX_LINE_BYTES + b"}\n"

    with pytest.raises(ProtocolError) as exc:
        decode_message(line)

    assert exc.value.code == "line_too_long"


def test_redaction_removes_cookie_and_url_query_values():
    source = "Cookie: SESSDATA=abc; bili_jct=def https://cdn/x.flv?token=xyz&expires=9"

    clean = redact_sensitive(source)

    assert "abc" not in clean and "def" not in clean and "xyz" not in clean
    assert "https://cdn/x.flv?[REDACTED]" in clean


def test_redaction_removes_bearer_api_key_and_known_cookie_values():
    source = "Authorization: Bearer bearer-secret api_key=api-secret SESSDATA=cookie-secret"

    clean = redact_sensitive(source)

    assert "bearer-secret" not in clean
    assert "api-secret" not in clean
    assert "cookie-secret" not in clean
    assert "Authorization: Bearer [REDACTED]" in clean
