# 多模态模型接口。读取密钥，将图像编码后请求模型，并解析 JSON 和统计用量。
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


# 模型配置、请求或解析失败时使用的异常类型。
class VLMError(RuntimeError):
    pass


class ModelBudgetExceeded(VLMError):
    pass


# 兼容 OpenAI 接口的多模态模型客户端。
class OpenAICompatibleVLM:
    """兼容 OpenAI 接口的多模态模型客户端。"""

    request_progress = staticmethod(nullcontext)

    # 保存配置并初始化当前对象的状态，供后续方法使用。
    def __init__(self, model: str | None = None, timeout_s: float = 90.0, max_requests: int = 12):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        # 优先读取百炼密钥，其次读取兼容接口使用的密钥变量。
        dashscope_api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        api_key = dashscope_api_key or os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise VLMError("缺少 DASHSCOPE_API_KEY 或 OPENAI_API_KEY，请在项目 .env 文件或环境变量中填写")
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        if not base_url and dashscope_api_key:
            base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self.model = model or os.getenv("VLN_MODEL", "qwen3.8-flash").strip()
        # 隐式重试也可能产生用量，统一由请求预算控制，不自动重发。
        self.client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=timeout_s, max_retries=0)
        self.calls = 0
        self.attempts = 0
        self.max_requests = int(max_requests)
        self.events = []
        self.prompt_tokens = 0
        self.completion_tokens = 0

    # 将 RGB 数组压缩为 JPEG，再编码为模型接口支持的 Base64 图片地址。
    @staticmethod
    def _image_data_url(rgb: np.ndarray) -> str:
        arr = np.asarray(rgb, dtype=np.uint8)
        image = Image.fromarray(arr, mode="RGB")
        buf = BytesIO()
        # JPEG 压缩可降低图像传输体积。
        image.save(buf, format="JPEG", quality=92, optimize=True)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    # 解析模型 JSON，兼容代码围栏或 JSON 前后的说明文字，无法解析则抛错。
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
                raise VLMError("模型回复中未找到 JSON 对象")
            try:
                obj = json.loads(raw[start:end + 1])
            except json.JSONDecodeError as exc:
                raise VLMError(f"模型返回的 JSON 格式错误， {exc}") from exc
        if not isinstance(obj, dict):
            raise VLMError("模型返回的 JSON 必须是对象")
        return obj

    # 发送文本和可选图像，解析结构化回复，并累计调用次数与输入输出 token 用量。
    def ask_json(self, prompt: str, rgb: np.ndarray | list[np.ndarray] | None = None, purpose="general") -> tuple[dict[str, Any], dict[str, Any]]:
        if self.attempts >= self.max_requests:
            raise ModelBudgetExceeded(f"模型请求已达到本次上限{self.max_requests}，不再发送请求")
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if rgb is not None:
            for frame in (rgb if isinstance(rgb, list) else [rgb]):
                content.append({"type": "image_url", "image_url": {"url": self._image_data_url(frame)}})
        started = time.monotonic()
        self.attempts += 1
        event = {"attempt": self.attempts, "purpose": purpose, "has_image": rgb is not None}
        self.events.append(event)
        try:
            # 此处发生模型网络调用，服务商可能记录用量并计费。
            with self.request_progress(f"等待模型 API 第 {self.attempts} 次请求（{purpose}）"):
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是谨慎的无人机导航模块。严格遵守要求的 JSON 字段格式，结合图像证据判断地标是否到达，文字说明使用中文。"},
                        {"role": "user", "content": content},
                    ],
                    temperature=0,
                )
        except Exception as exc:
            event.update(status="api_error", error_type=type(exc).__name__, elapsed_s=round(time.monotonic()-started,4))
            raise VLMError(f"多模态模型请求失败 ({type(exc).__name__}): {exc}") from exc
        elapsed = time.monotonic() - started
        usage = getattr(response, "usage", None)
        # 保存耗时和服务端返回的 token 数，用于后续成本统计。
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
            raise VLMError("模型响应缺少有效的文本内容") from exc
        event["status"] = "success"
        return obj, info
