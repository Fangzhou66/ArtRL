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
FREE_CONTEXT = 65536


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

    def __init__(self, effort: float | None = 1.0) -> None:
        from tml_renderers import renderers

        self.renderer = renderers.Inkling2(effort=effort)
        self.tokenizer = self.renderer.tokenizer

    def render_payload(self, system: str, messages: list[dict[str, Any]]):
        """Render ``miniswe_agent`` payload messages -> ``(prompt_tokens, parser)``."""
        from tml_renderers import chat

        raw = [{"role": "system", "content": system}]
        for m in messages:
            c = m.get("content", "")
            text = (
                "".join(b.get("text", "") for b in c if isinstance(b, dict))
                if isinstance(c, list)
                else str(c)
            )
            raw.append({"role": m["role"], "content": text})
        om = chat.OpenAIMessage.from_openai_chat_dicts(raw)
        spans, parser = self.renderer.render_for_completion(om)
        return [t for s in spans for t in s.span.tokens], parser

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

    async def complete(
        self, session_id: str, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        import tinker

        _ = session_id
        prompt_ids, parser = self.chat.render_payload(
            payload.get("system", ""),
            payload.get("messages", []),
        )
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
            self.meter.reserve(prefill=len(prompt_ids), sample=len(tokens))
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
