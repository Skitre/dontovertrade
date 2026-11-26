"""`ByokOpenAITraderAgent`: Pure-stdlib (`urllib.request`) OpenAI-compatible Function-Calling Trader Agent.

Seamlessly connects AlphaTrader-Solo's Skill-Harness to:
- OpenAI (`/v1/chat/completions`)
- DeepSeek (`https://api.deepseek.com/v1`)
- Self-hosted `vLLM` `Qwen3-8B` / `Qwen2.5` on `141GB H20` (`http://localhost:8000/v1`)
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from alpha_solo.harness.tools import get_openai_tool_specs


class ByokOpenAITraderAgent:
    """Zero-dependency OpenAI-compatible chat completions adapter with tool-calling & `<think>` stripping."""

    THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
    INLINE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        model: str = "Qwen/Qwen3-8B",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_sec: float = 45.0,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_sec = float(timeout_sec)
        self.extra_body = dict(extra_body or {})

    def __call__(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        return self.step(system_prompt, messages, available_tools)

    @staticmethod
    def _to_openai_messages(
        system_prompt: str,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        oa_msgs: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for m in messages:
            role = str(m.get("role", "user"))
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                entry: Dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                if tcs:
                    entry["tool_calls"] = [
                        {
                            "id": str(tc.get("id", "call_1")),
                            "type": "function",
                            "function": {
                                "name": str(tc["name"]),
                                "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                            },
                        }
                        for tc in tcs
                    ]
                oa_msgs.append(entry)
            elif role == "tool":
                oa_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(m.get("tool_call_id", "call_1")),
                        "name": str(m.get("name", "")),
                        "content": str(m.get("content") or "{}"),
                    }
                )
            else:
                oa_msgs.append({"role": "user", "content": str(m.get("content") or "")})
        return oa_msgs

    def step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        available_tools: List[str],
    ) -> Dict[str, Any]:
        url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        tool_specs = get_openai_tool_specs(available_tools)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self._to_openai_messages(system_prompt, messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tool_specs:
            payload["tools"] = tool_specs
            payload["tool_choice"] = "auto"
        payload.update(self.extra_body)

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "AlphaTrader-Solo/0.2",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw_json = json.loads(resp.read().decode("utf-8"))

        return self.parse_completion_response(raw_json)

    @classmethod
    def parse_completion_response(cls, raw_json: Dict[str, Any]) -> Dict[str, Any]:
        choices = raw_json.get("choices") or []
        if not choices:
            return {"text": "", "tool_calls": []}

        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
        clean_text = cls.THINK_BLOCK_RE.sub("", content).strip()

        parsed_calls: List[Dict[str, Any]] = []
        for idx, tc in enumerate(msg.get("tool_calls") or [], start=1):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                try:
                    args_dict = json.loads(raw_args or "{}")
                except json.JSONDecodeError:
                    args_dict = {}
            parsed_calls.append(
                {
                    "id": str(tc.get("id") or f"oa_call_{idx}"),
                    "name": str(fn.get("name") or ""),
                    "arguments": args_dict if isinstance(args_dict, dict) else {},
                }
            )

        # Fallback: parse inline `<tool_call>{...}</tool_call>` tags emitted by raw Qwen3 / Hermes templates
        if not parsed_calls and "<tool_call>" in clean_text:
            for idx, match in enumerate(cls.INLINE_TOOL_CALL_RE.finditer(clean_text), start=1):
                try:
                     inline_obj = json.loads(match.group(1))
                     parsed_calls.append(
                         {
                             "id": f"inline_call_{idx}",
                             "name": str(inline_obj.get("name") or ""),
                             "arguments": dict(inline_obj.get("arguments") or {}),
                         }
                     )
                except Exception:
                    continue
            clean_text = cls.INLINE_TOOL_CALL_RE.sub("", clean_text).strip()

        return {"text": clean_text, "tool_calls": parsed_calls}
