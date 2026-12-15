# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tinker policy model & multi-turn agent adapter for ``examples/swe_tinker_free``.

Defaults to Tinker's $0 free-tier ``thinkingmachines/Inkling-2-Mini:peft:65536:free``
with ``tml_renderers.renderers.Inkling2``. Non-free Tinker models (such as
``Qwen/Qwen3-8B`` or ``Qwen/Qwen3.5-4B``) are blocked unless ``--allow-paid``
is passed explicitly, so casual runs cannot incur unexpected charges.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
PAID_MINI_MODEL = "thinkingmachines/Inkling-2-Mini"
FREE_CONTEXT = 65536


def prices_for_model(model: str):
    """Return Tinker ``Prices`` rate card for ``model`` ($0 for ``:free``)."""
    from backbone.tinker import generate as gen_mod

    if model.endswith(":free"):
        return gen_mod.Prices(0.0, 0.0, 0.0, 0.0, source="Tinker: " + model)
    if ":peft:262144" in model:
        return gen_mod.Prices(
            prefill=0.15,
            cached_prefill=0.015,
            sample=0.50,
            train=1.50,
            source="thinkingmachines.ai/tinker/pricing Inkling-2-Mini 256K",
        )
    if "Inkling-2-Mini" in model:
        return gen_mod.Prices(
            prefill=0.15,
            cached_prefill=0.015,
            sample=0.50,
            train=0.75,
            source="thinkingmachines.ai/tinker/pricing Inkling-2-Mini 64K",
        )
    return gen_mod.Prices(0.0, 0.0, 0.0, 0.0, source="Tinker: " + model)


def require_model(model: str, *, allow_paid: bool = False) -> str:
    """Validate ``model``: refuse non-``:free`` models unless ``allow_paid=True``."""
    if not allow_paid and not model.endswith(":free"):
        raise SystemExit(
            f"refusing paid model {model!r}: pass --allow-paid to use a paid Tinker model, "
            f"or use the $0 free tier ({FREE_MODEL})"
        )
    return model


@dataclasses.dataclass
class TurnTrace:
    """One captured model generation inside a multi-turn ``miniswe_agent`` episode."""

    turn: int
    prompt_tokens: list[int]
    completion_tokens: list[int]
    completion_logprobs: list[float]
    text: str
    thinking_chars: int
    stop_reason: str
    parse_error: str | None = None


class InklingChat:
    """Wrapper over ``tml_renderers.renderers.Inkling2`` for multi-turn chat."""

    def __init__(self, effort: float | None = 0.0) -> None:
        from tml_renderers import renderers

        self.renderer = renderers.Inkling2(effort=effort)
        self.tokenizer = self.renderer.tokenizer

    @staticmethod
    def _normalize_messages(
        messages: list[dict[str, Any]], *, system: str | None = None
    ) -> list[dict[str, str]]:
        raw: list[dict[str, str]] = (
            [{"role": "system", "content": system}] if system is not None else []
        )
        for m in messages:
            c = m.get("content", "")
            text = (
                "".join(b.get("text", "") for b in c if isinstance(b, dict))
                if isinstance(c, list)
                else str(c)
            )
            raw.append({"role": str(m["role"]), "content": text})
        return raw

    def render_payload(self, system: str, messages: list[dict[str, Any]]):
        """Render ``miniswe_agent`` payload messages -> ``(prompt_tokens, parser)``."""
        spans, _om, parser = self.render_spans(system, messages)
        return [t for s in spans for t in s.span.tokens], parser

    def render_spans(self, system: str, messages: list[dict[str, Any]]):
        """Render payload -> ``(TokenSpans, OpenAIMessageList, parser)`` for TITO."""
        from tml_renderers import chat

        om = chat.OpenAIMessage.from_openai_chat_dicts(
            self._normalize_messages(messages, system=system)
        )
        spans, parser = self.renderer.render_for_completion(om)
        return spans, om, parser

    def bridge_payload(
        self,
        prefix_spans: list[Any],
        last_completion_tokens: list[int],
        history_om: Any,
        system: str,
        all_messages: list[dict[str, Any]],
        new_messages: list[dict[str, Any]],
    ):
        """Extend prior rendered spans + raw completion tokens with new env messages (TITO)."""
        from tml_renderers import chat

        prefix = list(prefix_spans) + [
            chat.TokenSpan(chat.EncodedTextTokenSpan(list(last_completion_tokens)))
        ]
        next_om = chat.OpenAIMessage.from_openai_chat_dicts(
            self._normalize_messages(new_messages)
        )
        full_spans, _delta, parser = self.renderer.bridge_to_next_turn(
            prefix, history_om, next_om
        )
        full_om = chat.OpenAIMessage.from_openai_chat_dicts(
            self._normalize_messages(all_messages, system=system)
        )
        return full_spans, full_om, parser

    def stop(self) -> list[int]:
        return list(self.renderer.stop())

    @staticmethod
    def parse(parser, tokens: list[int]) -> tuple[str, int, str | None]:
        """Extract visible response text and thinking length from sampled tokens."""
        from tml_renderers import chat

        try:
            msgs = list(parser.parse_tokens(list(tokens)))
            err = None
        except ValueError as exc:
            msgs = list(getattr(exc, "completed_messages", []) or [])
            err = type(exc).__name__
        text_parts: list[str] = []
        thinking = 0
        for m in msgs:
            c = m.content
            if isinstance(c, chat.Text):
                text_parts.append(c.text)
            elif isinstance(c, chat.Thinking):
                thinking += len(c.text)
        return "\n".join(text_parts), thinking, err


class TinkerEpisodeAdapter:
    """``harness.agents.spec``-compatible adapter capturing token/logprob traces for RL."""

    def __init__(
        self,
        client,
        chat_: InklingChat,
        *,
        max_context_tokens: int = FREE_CONTEXT,
        max_turn_tokens: int = 8192,
        temperature: float = 1.0,
        sem: asyncio.Semaphore | None = None,
        meter=None,
    ) -> None:
        self.client = client
        self.chat = chat_
        self.max_context_tokens = max_context_tokens
        self.max_turn_tokens = max_turn_tokens
        self.temperature = temperature
        self.sem = sem or asyncio.Semaphore(16)
        self.meter = meter
        self.traces: list[TurnTrace] = []
        self._prev_tokens: list[int] = []
        self._prefix_spans: list[Any] | None = None
        self._history_om: Any = None
        self._last_completion: list[int] = []
        self._msg_count = 0

    async def complete(
        self, session_id: str, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        import tinker

        _ = session_id
        system = payload.get("system", "")
        messages = list(payload.get("messages", []))
        spans: list[Any] | None = None
        om: Any = None
        if (
            hasattr(self.chat, "bridge_payload")
            and self._prefix_spans is not None
            and self._last_completion
            and 0 < self._msg_count < len(messages)
            and messages[self._msg_count].get("role") == "assistant"
        ):
            new_msgs = messages[self._msg_count + 1 :]
            try:
                spans, om, parser = self.chat.bridge_payload(
                    self._prefix_spans,
                    self._last_completion,
                    self._history_om,
                    system,
                    messages,
                    new_msgs,
                )
                prompt_ids = [t for s in spans for t in s.span.tokens]
            except Exception:  # noqa: BLE001 -- fall back to full render if history edited
                spans = None
                om = None
        if spans is None:
            if hasattr(self.chat, "render_spans"):
                spans, om, parser = self.chat.render_spans(system, messages)
                prompt_ids = [t for s in spans for t in s.span.tokens]
            else:
                prompt_ids, parser = self.chat.render_payload(system, messages)
        avail = self.max_context_tokens - len(prompt_ids) - 64
        if avail <= 64:
            return {
                "content": [{"type": "text", "text": ""}],
                "stop_reason": "length",
                "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
            }
        max_toks = min(self.max_turn_tokens, avail)
        params = tinker.SamplingParams(
            max_tokens=max_toks,
            temperature=self.temperature,
            stop=self.chat.stop(),
        )
        async with self.sem:
            resp = await asyncio.wait_for(
                self.client.sample(
                    prompt=tinker.ModelInput.from_ints(prompt_ids),
                    num_samples=1,
                    sampling_params=params,
                ),
                timeout=120.0,
            )
        seq = resp.sequences[0]
        tokens = list(seq.tokens)
        logprobs = [float(x) for x in (seq.logprobs or [0.0] * len(tokens))]
        if self.meter is not None:
            prev_len = len(self._prev_tokens)
            cached = (
                prev_len
                if prev_len and prompt_ids[:prev_len] == self._prev_tokens
                else 0
            )
            self.meter.reserve(
                prefill=len(prompt_ids) - cached,
                cached_prefill=cached,
                sample=len(tokens),
            )
        self._prev_tokens = list(prompt_ids) + tokens
        self._prefix_spans = list(spans) if spans is not None else None
        self._history_om = om
        self._last_completion = tokens
        self._msg_count = len(messages)
        text, thinking_chars, parse_err = self.chat.parse(parser, tokens)
        stop_reason = "length" if str(seq.stop_reason) == "length" else "end_turn"
        self.traces.append(
            TurnTrace(
                turn=len(self.traces) + 1,
                prompt_tokens=prompt_ids,
                completion_tokens=tokens,
                completion_logprobs=logprobs,
                text=text,
                thinking_chars=thinking_chars,
                stop_reason=stop_reason,
                parse_error=parse_err,
            )
        )
        return {
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop_reason,
            "usage": {"input_tokens": len(prompt_ids), "output_tokens": len(tokens)},
        }
