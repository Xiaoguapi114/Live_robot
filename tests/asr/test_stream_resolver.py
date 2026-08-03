import json
from pathlib import Path
import traceback

import pytest

from web_bot.asr.stream_resolver import StreamResolutionError, resolve_stream


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "room_play_info_live.json"
ROOM_INIT_URL = "https://api.live.bilibili.com/room/v1/Room/room_init"
PLAY_INFO_URL = "https://api.live.bilibili.com/xlive/web-room/v2/index/getRoomPlayInfo"


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self.headers = {"content-type": "application/json"}
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("HTTP request failed")


class FakeSession:
    def __init__(self, room_init, play_info):
        self.room_init = FakeResponse(room_init)
        self.play_info = FakeResponse(play_info)
        self.headers = {}
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, params, timeout))
        if url == ROOM_INIT_URL:
            return self.room_init
        if url == PLAY_INFO_URL:
            return self.play_info
        raise AssertionError("unexpected resolver endpoint")


@pytest.fixture
def play_info():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def live_session(play_info):
    return FakeSession(
        {"code": 0, "message": "0", "data": {"room_id": 654321, "live_status": 1}},
        play_info,
    )


def test_resolver_prefers_http_flv_and_builds_url(live_session):
    result = resolve_stream(123456, cookie="SESSDATA=fixture", session=live_session)

    assert result.input_room_id == 123456
    assert result.real_room_id == 654321
    assert result.protocol == "http_stream"
    assert result.format == "flv"
    assert result.codec == "avc"
    assert result.stream_url == "https://example.invalid/live-bvc/stream.flv?token=fixture&expires=1"
    assert live_session.headers["Cookie"] == "SESSDATA=fixture"
    assert live_session.calls == [
        (ROOM_INIT_URL, {"id": 123456}, (5, 10)),
        (
            PLAY_INFO_URL,
            {
                "room_id": 654321,
                "protocol": "0,1",
                "format": "0,1,2",
                "codec": "0,1",
                "qn": 10000,
                "platform": "web",
                "ptype": 8,
            },
            (5, 10),
        ),
    ]


def test_resolver_identifies_room_when_bilibili_requires_browser_user_agent(live_session):
    live_session.headers["User-Agent"] = "python-requests/2.x"
    original_get = live_session.get

    def get_with_bilibili_header_check(url, params, timeout):
        if not live_session.headers.get("User-Agent", "").startswith("Mozilla/5.0"):
            return FakeResponse({}, status_code=412)
        return original_get(url, params, timeout)

    live_session.get = get_with_bilibili_header_check

    result = resolve_stream(123456, session=live_session)

    assert result.real_room_id == 654321


def test_resolver_builds_current_bilibili_trailing_query_delimiter_shape(
    live_session, play_info
):
    codec = play_info["data"]["playurl_info"]["playurl"]["stream"][1]["format"][0][
        "codec"
    ][0]
    codec["base_url"] = "/live-bvc/stream.flv?"
    codec["url_info"][0]["extra"] = "expires=1&token=fixture"
    live_session.play_info = FakeResponse(play_info)

    result = resolve_stream(123456, session=live_session)

    assert result.stream_url == (
        "https://example.invalid/live-bvc/stream.flv?expires=1&token=fixture"
    )


@pytest.mark.parametrize(
    ("room_id", "expected"),
    [
        ("https://live.bilibili.com/blanc/88?from=fixture", 88),
        ("88", 88),
    ],
)
def test_resolver_normalizes_live_url_and_short_room_id(room_id, expected, live_session):
    result = resolve_stream(room_id, session=live_session)

    assert result.input_room_id == expected
    assert live_session.calls[0][1] == {"id": expected}


def test_resolver_rejects_offline_rooms_without_requesting_play_info(live_session):
    live_session.room_init = FakeResponse(
        {"code": 0, "message": "0", "data": {"room_id": 654321, "live_status": 0}}
    )

    with pytest.raises(StreamResolutionError) as exc:
        resolve_stream(123456, session=live_session)

    assert exc.value.code == "room_offline"
    assert len(live_session.calls) == 1


def test_resolver_maps_api_errors_to_a_stable_non_sensitive_code(live_session):
    live_session.play_info = FakeResponse(
        {"code": -400, "message": "temporary?token=secret-query", "data": {}}
    )

    with pytest.raises(StreamResolutionError) as exc:
        resolve_stream(123456, session=live_session)

    assert exc.value.code == "stream_resolve_failed"
    assert "secret-query" not in exc.value.message
    assert "token=" not in exc.value.message


def test_resolver_rejects_missing_playurl_info(live_session, play_info):
    del play_info["data"]["playurl_info"]
    live_session.play_info = FakeResponse(play_info)

    with pytest.raises(StreamResolutionError) as exc:
        resolve_stream(123456, session=live_session)

    assert exc.value.code == "stream_resolve_failed"


def test_resolver_rejects_malformed_candidate_arrays(live_session, play_info):
    play_info["data"]["playurl_info"]["playurl"]["stream"] = {"not": "a list"}
    live_session.play_info = FakeResponse(play_info)

    with pytest.raises(StreamResolutionError) as exc:
        resolve_stream(123456, session=live_session)

    assert exc.value.code == "stream_resolve_failed"


def test_resolver_falls_back_to_hls_when_flv_is_unavailable(live_session, play_info):
    streams = play_info["data"]["playurl_info"]["playurl"]["stream"]
    play_info["data"]["playurl_info"]["playurl"]["stream"] = [streams[0]]
    live_session.play_info = FakeResponse(play_info)

    result = resolve_stream(123456, session=live_session)

    assert result.protocol == "http_hls"
    assert result.format == "fmp4"
    assert result.codec == "hev"
    assert result.stream_url == "https://fallback.invalid/live-bvc/fallback.m4s?token=fallback"


def test_resolver_skips_malformed_host_and_uses_valid_fallback(live_session, play_info):
    streams = play_info["data"]["playurl_info"]["playurl"]["stream"]
    streams[1]["format"][0]["codec"][0]["url_info"][0]["host"] = (
        "https://[token=synthetic-secret]"
    )
    live_session.play_info = FakeResponse(play_info)

    result = resolve_stream(123456, session=live_session)

    assert result.protocol == "http_hls"
    assert result.format == "fmp4"
    assert result.codec == "hev"
    assert result.stream_url == "https://fallback.invalid/live-bvc/fallback.m4s?token=fallback"


@pytest.mark.parametrize(
    ("host", "rejected_value"),
    [
        ("https://example.invalid#token=fragment-secret", "fragment-secret"),
        ("https://example.invalid:99999", "99999"),
        ("https://example.invalid/unexpected-path", "unexpected-path"),
        ("https://example.invalid?token=query-secret", "query-secret"),
        ("https://synthetic-user@example.invalid", "synthetic-user"),
        ("https://:80", ":80"),
    ],
)
def test_resolver_skips_non_origin_hosts_and_uses_valid_fallback(
    host, rejected_value, live_session, play_info
):
    streams = play_info["data"]["playurl_info"]["playurl"]["stream"]
    streams[1]["format"][0]["codec"][0]["url_info"][0]["host"] = host
    live_session.play_info = FakeResponse(play_info)

    result = resolve_stream(123456, session=live_session)

    assert result.protocol == "http_hls"
    assert result.format == "fmp4"
    assert result.codec == "hev"
    assert result.stream_url == "https://fallback.invalid/live-bvc/fallback.m4s?token=fallback"
    assert rejected_value not in result.stream_url


@pytest.mark.parametrize(
    "host",
    [
        "https://example.invalid?",
        "https://example.invalid#",
        " https://example.invalid",
        "\x00https://example.invalid",
        "https://exam\rple.invalid",
        "https://exam\nple.invalid",
        "https://exam\tple.invalid",
        "https://example.invalid ",
    ],
)
def test_resolver_skips_noncanonical_origin_text_and_uses_valid_fallback(
    host, live_session, play_info
):
    streams = play_info["data"]["playurl_info"]["playurl"]["stream"]
    streams[1]["format"][0]["codec"][0]["url_info"][0]["host"] = host
    live_session.play_info = FakeResponse(play_info)

    result = resolve_stream(123456, session=live_session)

    assert result.protocol == "http_hls"
    assert result.format == "fmp4"
    assert result.codec == "hev"
    assert result.stream_url == "https://fallback.invalid/live-bvc/fallback.m4s?token=fallback"


def test_resolver_hides_transport_exception_chain_details():
    class TransportFailingSession:
        headers = {}

        def get(self, url, params, timeout):
            raise RuntimeError("https://transport.invalid/?token=transport-secret")

    with pytest.raises(StreamResolutionError) as exc:
        resolve_stream(123456, session=TransportFailingSession())

    rendered = "".join(traceback.format_exception(exc.value))
    assert exc.value.code == "stream_resolve_failed"
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None
    assert "transport-secret" not in rendered
    assert "token=" not in rendered


def test_resolver_rejects_invalid_room_ids_without_http_requests(live_session):
    with pytest.raises(StreamResolutionError) as exc:
        resolve_stream("not-a-room", session=live_session)

    assert exc.value.code == "invalid_room_id"
    assert live_session.calls == []
