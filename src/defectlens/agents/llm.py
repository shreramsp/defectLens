"""Thin Gemini client: structured output, disk cache, retries, usage logging, tracing.

Every agent call goes through ``LLM.generate`` so that all of them get, for free:
- **Structured output:** the reply must match a Pydantic schema (Gemini enforces the JSON shape).
- **Cache:** identical requests (same model, prompt, images, schema, settings) are answered
  from disk, so re-running a notebook costs nothing and gives identical results.
- **Retries:** rate-limit and server errors are retried with exponential backoff.
- **Usage log:** tokens in / out / thinking and latency for every call (JSONL), so each
  report's token use and speed can be measured.
- **Tracing (AgentOps):** each call is recorded as a span in MLflow Tracing when MLflow is
  available, so every step of a workflow can be inspected in the MLflow UI.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel

DEFAULT_CACHE = Path(".cache/llm")


def image_to_bytes(img: Image.Image, max_side: int = 512, quality: int = 90) -> bytes:
    """JPEG-encode an image, downsized so its longer side is at most ``max_side`` (fewer image tokens)."""
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


@dataclass
class CallRecord:
    step: str
    model: str
    prompt_tokens: int
    output_tokens: int
    thinking_tokens: int
    latency_s: float
    cached: bool
    timestamp: float = field(default_factory=time.time)


class LLM:
    """Gemini wrapper. ``api_key`` defaults to the ``GEMINI_API_KEY`` environment variable."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | str = DEFAULT_CACHE,
        usage_log: Path | str | None = None,
        max_retries: int = 5,
        offline: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.usage_log = Path(usage_log) if usage_log else None
        self.max_retries = max_retries
        self.offline = offline  # True = cache only, never call the API (tests, demo replay)
        self.records: list[CallRecord] = []
        self._local = threading.local()  # per-thread call lists for track()
        self._lock = threading.Lock()  # one writer at a time for the usage log
        self._client = None
        self._api_key = api_key

    @property
    def client(self):
        if self._client is None:
            from google import genai

            key = self._api_key or os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set (put it in .env, or enter it when prompted).")
            self._client = genai.Client(api_key=key)
        return self._client

    def _key(self, model, system, parts, schema, temperature, thinking) -> str:
        h = hashlib.sha256()
        for piece in (
            model,
            system,
            schema.__name__,
            json.dumps(schema.model_json_schema(), sort_keys=True),
            str(temperature),
            str(thinking),
        ):
            h.update(piece.encode())
        for p in parts:
            h.update(p if isinstance(p, bytes) else p.encode())
        return h.hexdigest()

    def generate(
        self,
        step: str,
        model: str,
        system: str,
        parts: list[str | bytes],
        schema: type[BaseModel],
        temperature: float = 0.0,
        thinking: str = "MINIMAL",
    ) -> BaseModel:
        """Send text and JPEG-image ``parts`` and return a validated ``schema`` instance."""
        key = self._key(model, system, parts, schema, temperature, thinking)
        cache_file = self.cache_dir / f"{key}.json"
        span_ctx = _span(step, model)
        with span_ctx as span:
            if cache_file.exists():
                data = json.loads(cache_file.read_text())
                rec = CallRecord(step, model, *data["usage"], latency_s=0.0, cached=True)
            elif self.offline:
                raise LookupError(f"No cached response for step '{step}' and offline mode is on.")
            else:
                data = self._call(model, system, parts, schema, temperature, thinking)
                cache_file.write_text(json.dumps(data))
                rec = CallRecord(step, model, *data["usage"], latency_s=data["latency_s"], cached=False)
            self._log(rec)
            result = schema.model_validate(data["output"])
            if span is not None:
                span.set_inputs(
                    {
                        "step": step,
                        "model": model,
                        "n_images": sum(isinstance(p, bytes) for p in parts),
                        "text": [p for p in parts if isinstance(p, str)],
                    }
                )
                span.set_outputs(data["output"])
                span.set_attributes(
                    {
                        "prompt_tokens": rec.prompt_tokens,
                        "output_tokens": rec.output_tokens,
                        "thinking_tokens": rec.thinking_tokens,
                        "cached": rec.cached,
                        "latency_s": rec.latency_s,
                    }
                )
            return result

    def _call(self, model, system, parts, schema, temperature, thinking) -> dict[str, Any]:
        from google.genai import errors, types

        contents = [types.Part.from_bytes(data=p, mime_type="image/jpeg") if isinstance(p, bytes) else p for p in parts]
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=temperature,
            thinking_config=types.ThinkingConfig(thinking_level=thinking),
        )
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(model=model, contents=contents, config=cfg)
                latency = time.perf_counter() - t0
                output = json.loads(resp.text)
                schema.model_validate(output)  # raise now (and retry) if the JSON is malformed
                u = resp.usage_metadata
                usage = [u.prompt_token_count or 0, u.candidates_token_count or 0, u.thoughts_token_count or 0]
                return {"output": output, "usage": usage, "latency_s": latency}
            except (errors.APIError, json.JSONDecodeError, ValueError) as e:
                code = getattr(e, "code", None)
                retryable = code in (429, 500, 502, 503, 504) or isinstance(e, (json.JSONDecodeError, ValueError))
                if attempt == self.max_retries or not retryable:
                    raise
                time.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")

    def _log(self, rec: CallRecord) -> None:
        self.records.append(rec)
        if getattr(self._local, "records", None) is not None:
            self._local.records.append(rec)
        if self.usage_log:
            self.usage_log.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, open(self.usage_log, "a") as f:
                f.write(json.dumps(rec.__dict__) + "\n")

    @contextmanager
    def track(self):
        """Collect the calls made by *this thread* inside the block (safe when runs are parallel)."""
        outer = getattr(self._local, "records", None)
        self._local.records = recs = []
        try:
            yield recs
        finally:
            self._local.records = outer
            if outer is not None:
                outer.extend(recs)

    @staticmethod
    def summarize(recs: list[CallRecord]) -> dict[str, float]:
        return {
            "calls": len(recs),
            "prompt_tokens": sum(r.prompt_tokens for r in recs),
            "output_tokens": sum(r.output_tokens for r in recs),
            "thinking_tokens": sum(r.thinking_tokens for r in recs),
            "latency_s": sum(r.latency_s for r in recs),
            "cached_calls": sum(r.cached for r in recs),
        }

    def usage_since(self, start_index: int) -> dict[str, float]:
        recs = self.records[start_index:]
        return {
            "calls": len(recs),
            "prompt_tokens": sum(r.prompt_tokens for r in recs),
            "output_tokens": sum(r.output_tokens for r in recs),
            "thinking_tokens": sum(r.thinking_tokens for r in recs),
            "latency_s": sum(r.latency_s for r in recs),
            "cached_calls": sum(r.cached for r in recs),
        }


def _span(step: str, model: str):
    """An MLflow tracing span if MLflow is installed and tracing is enabled, else a no-op."""
    if os.environ.get("DEFECTLENS_TRACING", "1") != "1":
        return nullcontext()
    try:
        import mlflow
        from mlflow.entities import SpanType
    except ImportError:
        return nullcontext()
    return mlflow.start_span(name=step, span_type=SpanType.LLM, attributes={"model": model})


def estimate_cost(usage: dict[str, float], prices: dict[str, dict[str, float]], model: str) -> float:
    """Cost from token counts and a price table ``{model: {"input": $/1M, "output": $/1M}}``.

    Prices are deliberately not stored in the repo: pass them from a local, git-ignored file.
    Thinking tokens are billed as output tokens.
    """
    p = prices[model]
    billed_output = usage["output_tokens"] + usage["thinking_tokens"]
    return (usage["prompt_tokens"] * p["input"] + billed_output * p["output"]) / 1e6
