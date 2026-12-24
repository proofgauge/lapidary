"""Optional vision-model transcription for worn inscription photographs."""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from typing import Any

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


def _api_key(provider: str) -> str:
    specific = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "openai-compatible": "OPENAI_API_KEY",
    }[provider]
    key = os.environ.get("LAPIDARY_VISION_API_KEY") or os.environ.get(specific, "")
    if not key:
        raise RuntimeError(
            f"Vision provider {provider} needs {specific} or LAPIDARY_VISION_API_KEY"
        )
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


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float = 60.0) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Vision API HTTP {exc.code}: {detail[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Vision API request failed: {exc.reason}") from exc
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Vision API returned non-JSON") from exc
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
    parsed = json.loads(text[start : end + 1])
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


def _normalize_base(base_url: str | None, default: str) -> str:
    return (base_url or default).rstrip("/")


def _chat_url(base_url: str | None) -> str:
    base = _normalize_base(base_url, "https://api.openai.com/v1")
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
        raise ValueError(f"Unknown vision provider {provider!r}. Use one of: {', '.join(PROVIDERS)}")
    key = _api_key(provider)
    model_name = model or _DEFAULT_MODELS[provider]
    prompt = (
        f"{_PROMPT} Target language for translation: {target_lang}. "
        f"Script hint: {script_hint}."
    )
    image_b64 = _png_b64(image)
    data_uri = f"data:image/png;base64,{image_b64}"

    if provider in {"openai", "openai-compatible"}:
        url = _chat_url(base_url)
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
        base = _normalize_base(base_url, "https://api.anthropic.com")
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
        base = _normalize_base(base_url, "https://generativelanguage.googleapis.com")
        url = f"{base}/v1beta/models/{model_name}:generateContent?key={key}"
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
        raw = _post_json(url, payload, {})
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
