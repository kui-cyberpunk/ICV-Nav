"""Send multimodal requests, parse JSON responses and track model usage."""
from __future__ import annotations

import base64
from contextlib import nullcontext
from io import BytesIO
import json
import os
import time
from typing import Any

import numpy as np
from PIL import Image
from openai import OpenAI


# Configuration, request and response failures share a common exception.
class VLMError(RuntimeError):
    pass


class ModelBudgetExceeded(VLMError):
    pass


class OpenAICompatibleVLM:
    """Vision-language client for OpenAI-compatible endpoints."""

    request_progress = staticmethod(nullcontext)

    def __init__(self, model: str | None = None, timeout_s: float = 90.0, max_requests: int = 12):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        # Prefer the DashScope key when both variables are present.
        dashscope_api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        api_key = dashscope_api_key or os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise VLMError("Set DASHSCOPE_API_KEY or OPENAI_API_KEY in .env or the environment")
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        if not base_url and dashscope_api_key:
            base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self.model = model or os.getenv("VLN_MODEL", "qwen3.8-flash").strip()
        # Count every request attempt against the budget, including network failures.
        self.client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=timeout_s, max_retries=0)
        self.calls = 0
        self.attempts = 0
        self.max_requests = int(max_requests)
        self.events = []
        self.prompt_tokens = 0
        self.completion_tokens = 0

    # Encode the RGB array as a JPEG data URL.
    @staticmethod
    def _image_data_url(rgb: np.ndarray) -> str:
        arr = np.asarray(rgb, dtype=np.uint8)
        image = Image.fromarray(arr, mode="RGB")
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=92, optimize=True)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    # Allow a JSON code fence or explanatory text around the object.
    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        raw = text.strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            start, end = raw.find("{"), raw.rfind("}")
            if start < 0 or end <= start:
                raise VLMError("No JSON object found in the model response")
            try:
                obj = json.loads(raw[start:end + 1])
            except json.JSONDecodeError as exc:
                raise VLMError(f"Invalid JSON in the model response: {exc}") from exc
        if not isinstance(obj, dict):
            raise VLMError("The model must return a JSON object")
        return obj

    # Track request attempts and tokens separately.
    def ask_json(self, prompt: str, rgb: np.ndarray | list[np.ndarray] | None = None, purpose="general") -> tuple[dict[str, Any], dict[str, Any]]:
        if self.attempts >= self.max_requests:
            raise ModelBudgetExceeded(f"Model request limit reached ({self.max_requests})")
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if rgb is not None:
            for frame in (rgb if isinstance(rgb, list) else [rgb]):
                content.append({"type": "image_url", "image_url": {"url": self._image_data_url(frame)}})
        started = time.monotonic()
        self.attempts += 1
        event = {"attempt": self.attempts, "purpose": purpose, "has_image": rgb is not None}
        self.events.append(event)
        try:
            # This call can incur provider charges.
            with self.request_progress(f"Model API request {self.attempts} ({purpose})"):
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": (
                            "Guide a simulated drone using the requested JSON schema. "
                            "Use visual evidence to judge arrival and write all explanations in English."
                        )},
                        {"role": "user", "content": content},
                    ],
                    temperature=0,
                )
        except Exception as exc:
            event.update(status="api_error", error_type=type(exc).__name__, elapsed_s=round(time.monotonic()-started,4))
            raise VLMError(f"Vision model request failed ({type(exc).__name__}): {exc}") from exc
        elapsed = time.monotonic() - started
        usage = getattr(response, "usage", None)
        # Preserve reported usage even if the response fails JSON parsing.
        info = {
            "elapsed_s": round(elapsed, 4),
            "model": self.model,
            "purpose": purpose,
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }
        self.calls += 1
        self.prompt_tokens += info["prompt_tokens"]
        self.completion_tokens += info["completion_tokens"]
        event.update(info)
        try:
            text = response.choices[0].message.content or ""
            obj = self._parse_json(text)
        except VLMError:
            event["status"] = "invalid_json"
            raise
        except (AttributeError, IndexError, TypeError) as exc:
            event["status"] = "invalid_response"
            raise VLMError("The model response lacks valid text content") from exc
        event["status"] = "success"
        return obj, info
