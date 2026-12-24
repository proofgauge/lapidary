"""Optional vision-model transcription for worn inscription photographs."""

from __future__ import annotations

import base64
import http.client
import io
import ipaddress
import json
import os
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

PROVIDERS = ("openai", "anthropic", "gemini", "openai-compatible")

_DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
    "gemini": "gemini-2.0-flash",
    "openai-compatible": "gpt-4o-mini",
}

_PROMPT = (
    "You are an epigrapher. Read the inscription in the image. "
    "Return ONLY a JSON object with keys: script, transcription, transliteration, "
    "translation, notes. transcription is the Unicode text of the ancient script. "
    "transliteration is a scholarly Romanization. translation is a modern rendering "
    "in the requested language. notes are brief paleographic or historical remarks. "
    "If a sign is uncertain, mark it with [?]. Do not invent a decipherment for an "
    "undeciphered script; say so in notes and leave translation empty."
)


_DEFAULT_BASES = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
}

_VENDOR_HOSTS = {
    "openai": "api.openai.com",
    "anthropic": "api.anthropic.com",
    "gemini": "generativelanguage.googleapis.com",
}

_VENDOR_KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _checked_base(provider: str, base_url: str | None) -> tuple[str, bool]:
    """Validate before credential lookup; return the URL and vendor-origin eligibility."""
    if provider == "openai-compatible" and base_url is None:
        raise ValueError("An explicit vision base URL is required for openai-compatible")
    base = _DEFAULT_BASES.get(provider, "") if base_url is None else base_url
    # Reject ambiguous URL syntax before urlsplit can silently strip characters.
    if (
        not isinstance(base, str)
        or not base
        or not base.isascii()
        or any(ord(ch) <= 32 or ord(ch) == 127 for ch in base)
        or any(ch in base for ch in "\\?#")
    ):
        raise ValueError("Invalid vision base URL")
    try:
        parsed = urlsplit(base)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid vision base URL") from None
    if (
        not host
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or "%" in parsed.netloc
        or port == 0
    ):
        raise ValueError("Invalid vision base URL")
    authority = f"[{host}]" if ":" in host else host
    if port is not None:
        authority += f":{port}"
    if parsed.netloc.lower() != authority.lower():
        raise ValueError("Invalid vision base URL")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and _is_loopback(host)):
        raise ValueError("Vision endpoints require HTTPS except for local loopback HTTP")
    vendor_origin = (
        provider in _VENDOR_HOSTS
        and parsed.scheme == "https"
        and host == _VENDOR_HOSTS[provider]
        and port in (None, 443)
    )
    return base.rstrip("/"), vendor_origin


def _api_key(provider: str, vendor_origin: bool) -> str:
    key = os.environ.get("LAPIDARY_VISION_API_KEY", "")
    if not key and vendor_origin:
        key = os.environ.get(_VENDOR_KEYS[provider], "")
    if not key:
        if vendor_origin:
            raise RuntimeError(
                f"Vision provider {provider} needs {_VENDOR_KEYS[provider]} or LAPIDARY_VISION_API_KEY"
            )
        raise RuntimeError("A custom or compatible vision endpoint needs LAPIDARY_VISION_API_KEY")
    if not key.isascii() or any(ord(ch) <= 32 or ord(ch) == 127 for ch in key):
        raise RuntimeError("Invalid vision API credential format")
    return key


def _png_b64(image: np.ndarray) -> str:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        pil = Image.fromarray(array, mode="L")
    else:
        pil = Image.fromarray(array, mode="RGB")
    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never replay a credential-bearing request to a different URL.
        return None


def _open_request(request: urllib.request.Request, timeout: float):
    handlers = [_NoRedirect()]
    if _is_loopback(urlsplit(request.full_url).hostname or ""):
        # Loopback requests must not be sent through an environment-configured proxy.
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers).open(request, timeout=timeout)


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float = 60.0) -> dict[str, Any]:
    try:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        with _open_request(request, timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        # Do not expose provider error bodies, request URLs, or exception reasons.
        if 300 <= exc.code < 400:
            raise RuntimeError("Vision API redirect refused") from None
        raise RuntimeError(f"Vision API HTTP {exc.code}") from None
    except (OSError, http.client.HTTPException, ValueError):
        raise RuntimeError("Vision API request failed") from None
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        raise RuntimeError("Vision API returned non-JSON") from None
    if not isinstance(parsed, dict):
        raise RuntimeError("Vision API returned an unexpected payload")
    return parsed


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise RuntimeError("Vision model did not return a JSON object")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        raise RuntimeError("Vision model returned invalid JSON") from None
    if not isinstance(parsed, dict):
        raise RuntimeError("Vision model JSON was not an object")
    return parsed


def _text_field(parsed: dict[str, Any], field: str) -> str:
    """Accept omitted or null fields as unknown, but never turn JSON values into text."""
    value = parsed.get(field)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise RuntimeError(f"Vision response field '{field}' must be a string or null")
    return value


def _openai_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError("Vision API response had no choices")
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def _anthropic_text(payload: dict[str, Any]) -> str:
    blocks = payload.get("content") or []
    return "".join(block.get("text", "") for block in blocks if isinstance(block, dict))


def _gemini_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini response had no candidates")
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    return "".join(part.get("text", "") for part in parts if isinstance(part, dict))


def _chat_url(base: str) -> str:
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def transcribe_inscription(
    image: np.ndarray,
    provider: str,
    model: str | None = None,
    base_url: str | None = None,
    target_lang: str = "en",
    script_hint: str = "auto",
) -> dict[str, str]:
    """Send an enhanced inscription image to a vision model and parse the reading."""
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown vision provider. Use one of: {', '.join(PROVIDERS)}")
    base, vendor_origin = _checked_base(provider, base_url)
    key = _api_key(provider, vendor_origin)
    model_name = model or _DEFAULT_MODELS[provider]
    if not isinstance(model_name, str):
        raise ValueError("Invalid vision model ID")
    if provider == "gemini" and (
        model_name in {".", ".."}
        or not all(ch.isascii() and (ch.isalnum() or ch in "._-") for ch in model_name)
    ):
        raise ValueError("Gemini vision model must be a single model ID")
    prompt = (
        f"{_PROMPT} Target language for translation: {target_lang}. "
        f"Script hint: {script_hint}."
    )
    image_b64 = _png_b64(image)
    data_uri = f"data:image/png;base64,{image_b64}"

    if provider in {"openai", "openai-compatible"}:
        url = _chat_url(base)
        payload = {
            "model": model_name,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
        }
        raw = _post_json(url, payload, {"Authorization": f"Bearer {key}"})
        parsed = _extract_json_object(_openai_text(raw))
    elif provider == "anthropic":
        url = base + "/v1/messages" if not base.endswith("/v1/messages") else base
        payload = {
            "model": model_name,
            "max_tokens": 800,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": image_b64},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        raw = _post_json(
            url,
            payload,
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        parsed = _extract_json_object(_anthropic_text(raw))
    else:
        url = f"{base}/v1beta/models/{model_name}:generateContent"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                    ]
                }
            ]
        }
        raw = _post_json(url, payload, {"x-goog-api-key": key})
        parsed = _extract_json_object(_gemini_text(raw))

    return {
        "provider": provider,
        "model": model_name,
        "script": _text_field(parsed, "script"),
        "transcription": _text_field(parsed, "transcription"),
        "transliteration": _text_field(parsed, "transliteration"),
        "translation": _text_field(parsed, "translation"),
        "notes": _text_field(parsed, "notes"),
        "target_lang": target_lang,
    }
