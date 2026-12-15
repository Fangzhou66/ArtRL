# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass

from backbone.torchtitan.rl.examples.dapo_math.data import DapoMathSample
from backbone.torchtitan.rl.rollout import Rollout
from backbone.torchtitan.rl.rubrics import RewardFn

logger = logging.getLogger(__name__)
_BOX_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
_ANSWER_LINE_RE = re.compile(r"Answer:\s*(.+?)\s*(?:\n|$)", re.IGNORECASE)
_STRIP_RE = re.compile(r"(?:\\left|\\right|\\displaystyle|\\text\{|\}|[$,\s])")
_WARNED_NO_MATH_VERIFY = False


def _last_boxed(text: str) -> str | None:
    starts = [m.end() for m in _BOX_RE.finditer(text or "")]
    for start in reversed(starts):
        depth, i = 1, start
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
    return None


def _fallback_extract_answer(response: str) -> str | None:
    boxed = _last_boxed(response)
    if boxed is not None:
        return boxed
    matches = _ANSWER_LINE_RE.findall(response or "")
    return matches[-1].strip() if matches else None


def _normalize_fallback(answer: str | None) -> str:
    if not answer:
        return ""
    text = answer.strip().strip("$").rstrip(".")
    text = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[dt]frac", r"\\frac", text)
    return _STRIP_RE.sub("", text).lower()


def score_math_response(response: str, ground_truth: str) -> float:
    """Score an ``Answer:`` or ``\\boxed{}`` expression with Math-Verify.

    Args:
        response: Model response containing a marked final answer.
        ground_truth: Expected answer from the dataset.

    Returns:
        ``1.0`` when the extracted final answer is mathematically equivalent to
        ``ground_truth``, otherwise ``0.0``.
    """
    global _WARNED_NO_MATH_VERIFY
    try:
        from math_verify import (
            ExprExtractionConfig,
            LatexExtractionConfig,
            LatexNormalizationConfig,
            parse,
            verify,
        )
        from math_verify.errors import TimeoutException
    except ImportError:
        if not _WARNED_NO_MATH_VERIFY:
            _WARNED_NO_MATH_VERIFY = True
            logger.warning(
                "math-verify is not installed; falling back to string normalization in score_math_response"
            )
        pred_norm = _normalize_fallback(_fallback_extract_answer(response))
        gold_norm = _normalize_fallback(ground_truth)
        return 1.0 if (pred_norm and pred_norm == gold_norm) else 0.0

    extraction = [
        LatexExtractionConfig(
            normalization_config=LatexNormalizationConfig(units=True),
            boxed_match_priority=0,
            try_extract_without_anchor=False,
        ),
        ExprExtractionConfig(try_extract_without_anchor=False),
    ]
    try:
        # RolloutWorker endpoints execute outside the process main thread, where
        # Math-Verify's signal-based timeout would make every parse return empty.
        timeout = 5 if threading.current_thread() is threading.main_thread() else None
        gold = parse(ground_truth, parsing_timeout=timeout)
        prediction = parse(
            response,
            extraction_config=extraction,
            extraction_mode="first_match",
            parsing_timeout=timeout,
        )
        return float(bool(gold) and verify(gold, prediction, timeout_seconds=timeout))
    except (Exception, TimeoutException):
        # Model output is untrusted; malformed LaTeX is an incorrect answer, not a
        # training-loop failure. Math-Verify raises `TimeoutException` from BaseException.
        return 0.0


class RewardMathVerify(RewardFn):
    """Binary reward for a mathematically equivalent final answer."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: DapoMathSample) -> float:
        """Return 1.0 when Math-Verify equates the response and ground truth.

        Args:
            rollout: Single-turn rollout produced for ``env_input``.
            env_input: Math sample carrying ``ground_truth``.

        Returns:
            Binary verification reward (``1.0`` or ``0.0``).
        """
        if not rollout.turns:
            return 0.0
        completion_message = rollout.turns[-1].completion_message
        response = (
            (completion_message.get("content") or "") if completion_message else ""
        )
        return score_math_response(response, env_input.ground_truth)
