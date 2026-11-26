"""Autonomous Trader Agent implementations (`BuiltinSkillTraderAgent`, `NaiveBaselineTraderAgent` & `ByokOpenAITraderAgent`)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from .builtin_trader import BuiltinSkillTraderAgent
from .byok_llm_trader import ByokOpenAITraderAgent
from .naive_baseline_trader import NaiveBaselineTraderAgent


class BaseTraderAgent(ABC):
    """Uniform step interface for all AlphaTrader-Solo policy models."""

    @abstractmethod
    def step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        """Return `{"text": str, "tool_calls": [{"id": str, "name": str, "arguments": dict}]}`."""

    def __call__(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        return self.step(system_prompt, messages, available_tools)


__all__ = [
    "BaseTraderAgent",
    "BuiltinSkillTraderAgent",
    "ByokOpenAITraderAgent",
    "NaiveBaselineTraderAgent",
]
