"""LLM access layer.

* `LLM` protocol: one method, `structured()`, which returns a validated Pydantic object.
* `AnthropicLLM`: forced tool-use for structured output, one validation retry, temperature fallback.
* `LoggedLLM`: wraps any LLM and records every call (prompt, output, latency, tokens) through a sink.
* `build_llm()`: picks the provider from settings.

`context` is an optional side-channel carrying the same data that was rendered into the prompt. Real
providers ignore it; the offline `FakeLLM` uses it so tests and demos don't have to parse prompt text.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model call failed or kept returning invalid output."""


class LLM(Protocol):
    model: str

    def structured(
        self,
        schema: type[T],
        *,
        system: str,
        user: str,
        name: str,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> T: ...


# --------------------------------------------------------------------------- Anthropic


class AnthropicLLM:
    def __init__(self, model: str, api_key: str | None = None, max_tokens: int = 2048, client: Any = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self._send_temperature = True
        self._tls = threading.local()

    # token usage of the most recent call on this thread, consumed by LoggedLLM
    def pop_usage(self) -> dict[str, int]:
        usage = getattr(self._tls, "usage", {})
        self._tls.usage = {}
        return usage

    def _create(self, kwargs: dict[str, Any]) -> Any:
        try:
            return self.client.messages.create(**kwargs)
        except Exception as e:  # some models reject `temperature`; drop it once and remember
            if "temperature" in kwargs and "temperature" in str(e).lower():
                self._send_temperature = False
                kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
                return self.client.messages.create(**kwargs)
            raise

    def structured(
        self,
        schema: type[T],
        *,
        system: str,
        user: str,
        name: str,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> T:
        tool = {
            "name": "emit_result",
            "description": f"Return the {name} result.",
            "input_schema": schema.model_json_schema(),
        }
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        last_error: Exception | None = None
        in_tok = out_tok = 0
        for _attempt in range(2):
            kwargs: dict[str, Any] = dict(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=messages,
                tools=[tool],
                tool_choice={"type": "tool", "name": "emit_result"},
            )
            if temperature is not None and self._send_temperature:
                kwargs["temperature"] = temperature
            try:
                resp = self._create(kwargs)
            except Exception as e:
                raise LLMError(f"{name}: API call failed: {e}") from e
            usage = getattr(resp, "usage", None)
            in_tok += getattr(usage, "input_tokens", 0) or 0
            out_tok += getattr(usage, "output_tokens", 0) or 0
            block = next((b for b in resp.content if getattr(b, "type", None) == "tool_use"), None)
            if block is None:
                last_error = LLMError(f"{name}: model returned no tool call")
                continue
            try:
                result = schema.model_validate(block.input)
                self._tls.usage = {"input_tokens": in_tok, "output_tokens": out_tok}
                return result
            except ValidationError as e:
                last_error = e
                messages = [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": resp.content},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "is_error": True,
                                "content": f"Invalid output: {e}. Call emit_result again with a valid object.",
                            }
                        ],
                    },
                ]
        self._tls.usage = {"input_tokens": in_tok, "output_tokens": out_tok}
        raise LLMError(f"{name}: no valid structured output after retry: {last_error}")


# --------------------------------------------------------------------------- logging wrapper

CallSink = Callable[[dict[str, Any]], None]


class LoggedLLM:
    """Records every call through `sink`. Never lets logging failures break the interview."""

    def __init__(self, inner: LLM, sink: CallSink):
        self.inner = inner
        self.sink = sink

    @property
    def model(self) -> str:
        return self.inner.model

    def structured(self, schema: type[T], *, system: str, user: str, name: str, session_id: str | None = None,
                   context: dict[str, Any] | None = None, temperature: float | None = None) -> T:
        t0 = time.perf_counter()
        error: str | None = None
        out: T | None = None
        try:
            out = self.inner.structured(
                schema, system=system, user=user, name=name, session_id=session_id,
                context=context, temperature=temperature,
            )
            return out
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            raise
        finally:
            usage_fn = getattr(self.inner, "pop_usage", None)
            usage = usage_fn() if callable(usage_fn) else {}
            try:
                self.sink(
                    {
                        "session_id": session_id,
                        "name": name,
                        "model": self.inner.model,
                        "prompt": f"[system]\n{system}\n\n[user]\n{user}",
                        "output": out.model_dump_json() if out is not None else None,
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                        "input_tokens": usage.get("input_tokens"),
                        "output_tokens": usage.get("output_tokens"),
                        "error": error,
                    }
                )
            except Exception:  # pragma: no cover - logging must never break the run
                pass


# --------------------------------------------------------------------------- factory


def build_llm(settings: Settings, sink: CallSink | None = None) -> LLM:
    if settings.llm_provider == "fake":
        from .fake_llm import FakeLLM

        inner: LLM = FakeLLM()
    elif settings.llm_provider == "anthropic":
        if not settings.anthropic_api_key:
            raise LLMError(
                "ANTHROPIC_API_KEY is not set. Set it, or run with LLM_PROVIDER=fake for an offline demo "
                "(the fake provider uses simple heuristics, not a real model)."
            )
        inner = AnthropicLLM(settings.model, api_key=settings.anthropic_api_key)
    else:
        raise LLMError(f"Unknown LLM_PROVIDER {settings.llm_provider!r} (use 'anthropic' or 'fake')")
    return LoggedLLM(inner, sink) if sink else inner


def dumps(obj: Any) -> str:  # tiny helper for debugging
    return json.dumps(obj, indent=2, default=str)
