"""Vision endpoint and credential boundaries; all transports are mocked."""

import io
import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from lapidary import vision

_VENDOR_ENV = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.payload


@pytest.fixture(autouse=True)
def isolated_network(monkeypatch):
    for name in (*_VENDOR_ENV, "LAPIDARY_VISION_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def forbid(*_args, **_kwargs):
        pytest.fail("A test attempted an unmocked network request")

    monkeypatch.setattr(vision.urllib.request, "build_opener", forbid)
    monkeypatch.setattr(vision.urllib.request, "urlopen", forbid)


@pytest.fixture
def image():
    return np.zeros((4, 6), dtype=np.float32)


def _capture_transport(monkeypatch, provider):
    content = json.dumps({"transcription": "A"})
    if provider in {"openai", "openai-compatible"}:
        payload = {"choices": [{"message": {"content": content}}]}
    elif provider == "anthropic":
        payload = {"content": [{"text": content}]}
    else:
        payload = {"candidates": [{"content": {"parts": [{"text": content}]}}]}
    calls = []

    def fake_open(request, timeout):
        calls.append((request, timeout))
        return FakeResponse(payload)

    monkeypatch.setattr(vision, "_open_request", fake_open)
    return calls


@pytest.mark.parametrize(
    "provider, env, base, expected, header",
    [
        ("openai", "OPENAI_API_KEY", None,
         "https://api.openai.com/v1/chat/completions", "authorization"),
        ("openai", "OPENAI_API_KEY", "https://api.openai.com:443/v1",
         "https://api.openai.com:443/v1/chat/completions", "authorization"),
        ("anthropic", "ANTHROPIC_API_KEY", None,
         "https://api.anthropic.com/v1/messages", "x-api-key"),
        ("gemini", "GEMINI_API_KEY", None,
         "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
         "x-goog-api-key"),
    ],
)
def test_vendor_keys_only_at_official_https_origins(monkeypatch, image, provider, env, base, expected, header):
    monkeypatch.setenv(env, "fake-vendor-key")
    calls = _capture_transport(monkeypatch, provider)
    result = vision.transcribe_inscription(image, provider, base_url=base)
    assert result["transcription"] == "A"
    assert len(calls) == 1
    request, _timeout = calls[0]
    assert request.full_url == expected and request.method == "POST"
    assert "fake-vendor-key" not in request.full_url
    headers = {key.lower(): value for key, value in request.header_items()}
    expected_value = "Bearer fake-vendor-key" if header == "authorization" else "fake-vendor-key"
    assert headers[header] == expected_value


@pytest.mark.parametrize(
    "provider, base",
    [
        ("openai", "https://api.openai.com:8443/v1"),
        ("openai", "https://example.invalid/v1"),
        ("openai", "https://api.openai.com.example.invalid/v1"),
        ("anthropic", "https://example.invalid"),
        ("gemini", "https://example.invalid"),
        ("openai-compatible", "https://api.openai.com/v1"),
        ("openai-compatible", "http://127.0.0.1:8000/v1"),
    ],
)
def test_no_vendor_fallback_to_custom_or_compatible(monkeypatch, image, provider, base):
    for env in _VENDOR_ENV:
        monkeypatch.setenv(env, "fake-vendor-key")
    with pytest.raises(RuntimeError, match="LAPIDARY_VISION_API_KEY"):
        vision.transcribe_inscription(image, provider, base_url=base)


@pytest.mark.parametrize(
    "base, expected",
    [
        ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1/chat/completions"),
        ("http://localhost:8000/v1", "http://localhost:8000/v1/chat/completions"),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1/chat/completions"),
        ("https://example.invalid/v1", "https://example.invalid/v1/chat/completions"),
    ],
)
def test_explicit_compatible_key_and_url(monkeypatch, image, base, expected):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-vendor-key")
    monkeypatch.setenv("LAPIDARY_VISION_API_KEY", "fake-dedicated-key")
    calls = _capture_transport(monkeypatch, "openai-compatible")
    assert vision.transcribe_inscription(image, "openai-compatible", base_url=base)["transcription"] == "A"
    request, _timeout = calls[0]
    assert request.full_url == expected
    assert request.get_header("Authorization") == "Bearer fake-dedicated-key"


def test_official_origin_keeps_explicit_key_precedence(monkeypatch, image):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-vendor-key")
    monkeypatch.setenv("LAPIDARY_VISION_API_KEY", "fake-dedicated-key")
    calls = _capture_transport(monkeypatch, "openai")
    vision.transcribe_inscription(image, "openai")
    request, _timeout = calls[0]
    assert request.get_header("Authorization") == "Bearer fake-dedicated-key"


def test_explicit_custom_key_for_named_provider(monkeypatch, image):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-vendor-key")
    monkeypatch.setenv("LAPIDARY_VISION_API_KEY", "fake-dedicated-key")
    calls = _capture_transport(monkeypatch, "anthropic")
    vision.transcribe_inscription(image, "anthropic", base_url="https://example.invalid")
    request, _timeout = calls[0]
    assert request.full_url == "https://example.invalid/v1/messages"
    assert request.get_header("X-api-key") == "fake-dedicated-key"


def test_compatible_requires_explicit_endpoint(monkeypatch, image):
    monkeypatch.setenv("LAPIDARY_VISION_API_KEY", "fake-dedicated-key")
    with pytest.raises(ValueError, match="explicit vision base URL"):
        vision.transcribe_inscription(image, "openai-compatible")


@pytest.mark.parametrize(
    "base",
    [
        "http://example.invalid/v1",
        "file:///private-placeholder",
        "https://private-placeholder@example.invalid/v1",
        "https://example.invalid/v1?private-placeholder",
        "https://example.invalid/v1#private-placeholder",
        "https://example.invalid:bad/v1",
        "https://example.invalid:65536/v1",
        "https://example.invalid:0/v1",
        "https://example.invalid:/v1",
        "https://[::1]bad/v1",
        "https://example.invalid/v1 ",
        "https://example.invalid\\v1",
        "",
    ],
)
def test_invalid_endpoints_fail_before_transport(monkeypatch, image, base):
    monkeypatch.setenv("LAPIDARY_VISION_API_KEY", "fake-dedicated-key")
    calls = _capture_transport(monkeypatch, "openai-compatible")
    with pytest.raises(ValueError) as failure:
        vision.transcribe_inscription(image, "openai-compatible", base_url=base)
    assert not calls
    assert "private-placeholder" not in str(failure.value)
    assert "fake-dedicated-key" not in str(failure.value)


@pytest.mark.parametrize("model", ["../model", "model?secret", "model#secret", "models/alternate", "model path"])
def test_gemini_single_model_id(monkeypatch, image, model):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-vendor-key")
    calls = _capture_transport(monkeypatch, "gemini")
    with pytest.raises(ValueError, match="single model ID"):
        vision.transcribe_inscription(image, "gemini", model=model)
    assert not calls


def test_invalid_credential_format_fails_without_echo(monkeypatch, image):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key\nprivate-placeholder")
    calls = _capture_transport(monkeypatch, "openai")
    with pytest.raises(RuntimeError, match="Invalid vision API credential format") as failure:
        vision.transcribe_inscription(image, "openai")
    assert not calls and "private-placeholder" not in str(failure.value)


@pytest.mark.parametrize("base", ["http://localhost:9", "http://127.0.0.1:9", "http://[::1]:9"])
def test_opener_blocks_redirects_and_loopback_proxies(monkeypatch, base):
    captured = []

    class Opener:
        def open(self, request, timeout):
            captured.append((request, timeout))
            return FakeResponse({"ok": True})

    def fake_build_opener(*handlers):
        redirect = next(handler for handler in handlers if isinstance(handler, vision._NoRedirect))
        assert redirect.redirect_request(None, None, 302, "", {}, "https://example.invalid") is None
        proxy = next(handler for handler in handlers if isinstance(handler, urllib.request.ProxyHandler))
        assert proxy.proxies == {}
        return Opener()

    monkeypatch.setattr(vision.urllib.request, "build_opener", fake_build_opener)
    monkeypatch.setenv("HTTP_PROXY", "http://example.invalid:8080")
    assert vision._post_json(base, {}, {"Authorization": "Bearer fake-dedicated-key"}) == {"ok": True}
    assert len(captured) == 1


@pytest.mark.parametrize("code, expected", [(302, "Vision API redirect refused"), (401, "Vision API HTTP 401")])
def test_http_errors_do_not_expose_url_credentials_or_response(monkeypatch, code, expected):
    calls = []

    def fake_open(request, _timeout):
        calls.append(request)
        raise urllib.error.HTTPError(
            "https://example.invalid/private-url", code, "private-reason",
            {"Location": "https://example.invalid/private-target"},
            io.BytesIO(b"fake-dedicated-key private-response"),
        )

    monkeypatch.setattr(vision, "_open_request", fake_open)
    with pytest.raises(RuntimeError) as failure:
        vision._post_json("https://example.invalid/v1", {}, {"Authorization": "Bearer fake-dedicated-key"})
    assert str(failure.value) == expected
    assert failure.value.__suppress_context__
    assert len(calls) == 1


@pytest.mark.parametrize("failure", [urllib.error.URLError("private-reason"), TimeoutError("private-reason")])
def test_network_failure_does_not_expose_details(monkeypatch, failure):
    def fake_open(*_args):
        raise failure

    monkeypatch.setattr(vision, "_open_request", fake_open)
    with pytest.raises(RuntimeError) as caught:
        vision._post_json("https://example.invalid/v1", {}, {})
    assert str(caught.value) == "Vision API request failed"
    assert caught.value.__suppress_context__
