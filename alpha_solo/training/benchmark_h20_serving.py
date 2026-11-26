#!/usr/bin/env python3
"""`benchmark_h20_serving.py`: High-Concurrency (`200+`) Load-Testing Suite for H20 `vLLM` Endpoint.

Evaluates a live OpenAI-compatible `vLLM` serving instance (`--base-url http://localhost:8000/v1`,
`--quantization fp8 --enable-prefix-caching`) OR runs a self-contained local multi-threaded mock
SSE server (`--mock-local`) on CPU with zero third-party dependencies.

Core Production Metrics Reported (`data/serving_loadtest_report.json`):
  - `effective_req_per_sec`: protocol-valid completed requests per wall-clock second
  - `raw_req_per_sec`: total completed requests per wall-clock second
  - `p50_ms`, `p95_ms`, `p99_ms`: end-to-end latency percentiles
  - `ttft_p50_ms`, `ttft_p95_ms`: Time-To-First-Token streaming latency percentiles
  - `protocol_valid_rate`: fraction of responses emitting valid Skill-Harness tool calls or `[SYMBOL]` output
  - `prefix_cache_est_hit_rate`: exact shared token prefix ratio across concurrent Skill-Harness prompts
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from alpha_solo.agents.byok_llm_trader import ByokOpenAITraderAgent
from alpha_solo.data_pipeline.trajectory_synthesizer import SYNTH_SEED, MultiStyleTrajectorySynthesizer
from alpha_solo.governance.evaluator import estimate_text_tokens
from alpha_solo.harness.skills import list_skill_summaries
from alpha_solo.harness.tools import ALL_TRADER_TOOLS, get_openai_tool_specs
from alpha_solo.harness.trader_harness import DecisionFactVerifier

VALID_TOOL_NAMES = frozenset(set(ALL_TRADER_TOOLS) | {"load_skill"})


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = rank - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 3)


def build_realistic_workload(num_requests: int, seed: int = SYNTH_SEED) -> List[Dict[str, Any]]:
    """Construct realistic Skill-Harness trading requests sharing the canonical system + skill catalog prefix."""
    synth = MultiStyleTrajectorySynthesizer(seed=seed)
    base_tasks = synth.build_seed_tasks(num_tasks=min(50, max(5, num_requests)))

    catalog_lines = [
        "你是 AlphaTrader-Solo 自主合约交易智能体，负责管理单一统一 USDT 保证金账户。",
        "核心纪律：1. 所有数值严格源自工具客观数据；2. 开仓前必查 market_snapshot 与技术结构；3. 止损只许收紧不许放宽；4. 结案按 [SYMBOL] 输出。",
        "当前处于 Skill-Harness 受控模式，可用 20 项交易技能目录：",
    ] + [f"  - {s['name']} ({s['family']}): {s['title']}" for s in list_skill_summaries()]
    shared_system_prompt = "\n".join(catalog_lines)

    workload: List[Dict[str, Any]] = []
    for idx in range(num_requests):
        task = base_tasks[idx % len(base_tasks)]
        sym = str(task["primary_symbol"])
        mode = idx % 3
        if mode == 0:
            avail_tools = ["load_skill"]
            user_content = (
                f"【全盘扫描阶段】白名单: {task['risk_config']['symbol_whitelist']}，"
                f"唤醒类型: {task['wake_kind']}，请加载合适战术技能启动盘面核验（req={idx}）。"
            )
        elif mode == 1:
            avail_tools = ["load_skill", "market_snapshot", "indicators", "kline_structure", "funding_history", "set_watch"]
            user_content = (
                f"已加载 `multi_tf_trend_alignment`，请并发读取 {sym} 的实时快照、指标、K线结构与资金费率（req={idx}）。"
            )
        else:
            avail_tools = []
            mark_px = task["market_setup"][sym]["mark_price"]
            user_content = (
                f"已完成客观数据读取：{sym} 现价 {mark_px}，EMA9>EMA21，费率 0.00012，请按 [SYMBOL] 格式输出简洁结案结论（req={idx}）。"
            )

        workload.append(
            {
                "req_id": idx,
                "symbol": sym,
                "system_prompt": shared_system_prompt,
                "user_content": user_content,
                "tools": get_openai_tool_specs(avail_tools),
            }
        )
    return workload


def estimate_prefix_cache_hit_rate(workload: List[Dict[str, Any]]) -> float:
    """Compute theoretical vLLM APC (Automatic Prefix Caching) hit ratio across the request stream."""
    if len(workload) <= 1:
        return 0.0

    cached_system_prefixes: set[str] = set()
    cached_system_plus_tools: set[Tuple[str, str]] = set()
    total_input_tokens = 0
    cached_tokens = 0

    for item in workload:
        sys_txt = item["system_prompt"]
        tools_txt = json.dumps(item["tools"], ensure_ascii=False, sort_keys=True)
        usr_txt = item["user_content"]

        sys_toks = estimate_text_tokens(sys_txt)
        tools_toks = estimate_text_tokens(tools_txt) if item["tools"] else 0
        usr_toks = estimate_text_tokens(usr_txt)
        req_total = sys_toks + tools_toks + usr_toks
        total_input_tokens += req_total

        if (sys_txt, tools_txt) in cached_system_plus_tools:
            cached_tokens += sys_toks + tools_toks
        elif sys_txt in cached_system_prefixes:
            cached_tokens += sys_toks

        cached_system_prefixes.add(sys_txt)
        cached_system_plus_tools.add((sys_txt, tools_txt))

    return round(cached_tokens / max(1, total_input_tokens), 4)


def verify_response_protocol(text: str, tool_calls: List[Dict[str, Any]]) -> bool:
    """Check whether model output conforms to Skill-Harness tool-call schema or `[SYMBOL]` conclusion."""
    if tool_calls:
        for tc in tool_calls:
            name = str(tc.get("name") or "")
            args = tc.get("arguments")
            if name not in VALID_TOOL_NAMES or not isinstance(args, dict):
                return False
        return True

    cleaned = ByokOpenAITraderAgent.THINK_BLOCK_RE.sub("", text or "").strip()
    if "<tool_call>" in cleaned:
        matches = list(ByokOpenAITraderAgent.INLINE_TOOL_CALL_RE.finditer(cleaned))
        if not matches:
            return False
        for m in matches:
            try:
                parsed = json.loads(m.group(1))
                if str(parsed.get("name") or "") not in VALID_TOOL_NAMES or not isinstance(parsed.get("arguments"), dict):
                    return False
            except Exception:
                return False
        return True

    return len(DecisionFactVerifier.SYMBOL_TAG_RE.findall(cleaned)) > 0


# =============================================================================
# High-Throughput Local Mock vLLM SSE Server (`--mock-local`)
# =============================================================================


class _HighBacklogHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 512


class _MockVLLMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            body = json.loads(raw)
        except Exception:
            body = {}

        is_stream = bool(body.get("stream", True))
        msgs = body.get("messages") or []
        last_user = str(msgs[-1].get("content") or "") if msgs else ""
        sym_match = re.search(r"\b(BTCUSDT|ETHUSDT|SOLUSDT)\b", last_user)
        sym = sym_match.group(1) if sym_match else "BTCUSDT"
        has_tools = bool(body.get("tools"))

        # Tiny realistic prefill + decode jitter (1.5ms TTFT, +1.5ms decode) so 400 reqs @ 200 concurrency run < 0.6s
        time.sleep(0.0015)

        if has_tools and "并发读取" in last_user:
            reply_content = f'<tool_call>{{"name": "market_snapshot", "arguments": {{"symbol": "{sym}"}}}}</tool_call>'
        elif has_tools:
            reply_content = '<tool_call>{"name": "load_skill", "arguments": {"skill_name": "multi_tf_trend_alignment"}}</tool_call>'
        else:
            reply_content = f"[{sym}] 现价客观核验完毕，多周期均线共振且资金费率温和，维持合规风控观察。"

        if not is_stream:
            resp_obj = {
                "id": "chatcmpl-mock-h20",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_content}, "finish_reason": "stop"}],
            }
            payload = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return

        mid = max(1, len(reply_content) // 2)
        chunk1 = json.dumps(
            {"id": "chatcmpl-mock", "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply_content[:mid]}}]},
            ensure_ascii=False,
        )
        chunk2 = json.dumps(
            {"id": "chatcmpl-mock", "choices": [{"index": 0, "delta": {"content": reply_content[mid:]}, "finish_reason": "stop"}]},
            ensure_ascii=False,
        )

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(f"data: {chunk1}\n\n".encode("utf-8"))
            self.wfile.flush()
            time.sleep(0.0015)
            self.wfile.write(f"data: {chunk2}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()
        except OSError:
            pass


# =============================================================================
# Single Request Executor (Streaming SSE TTFT + Non-Streaming Support)
# =============================================================================


def _send_one_request(
    endpoint_url: str,
    api_key: str,
    model: str,
    item: Dict[str, Any],
    stream: bool,
    timeout_sec: float,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": item["system_prompt"]},
            {"role": "user", "content": item["user_content"]},
        ],
        "temperature": 0.1,
        "max_tokens": 256,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if item["tools"]:
        payload["tools"] = item["tools"]
        payload["tool_choice"] = "auto"

    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err = ""
    for attempt in range(4):
        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None
        content_parts: List[str] = []
        tool_call_accum: Dict[int, Dict[str, str]] = {}

        try:
            req = urllib.request.Request(endpoint_url, data=body_bytes, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if not stream:
                    raw_body = json.loads(resp.read().decode("utf-8"))
                    e2e_ms = (time.perf_counter() - t0) * 1000.0
                    parsed = ByokOpenAITraderAgent.parse_completion_response(raw_body)
                    proto_ok = verify_response_protocol(parsed["text"], parsed["tool_calls"])
                    return {
                        "ok": True,
                        "e2e_ms": e2e_ms,
                        "ttft_ms": e2e_ms,
                        "protocol_valid": proto_ok,
                    }

                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    c_piece = delta.get("content")
                    tc_deltas = delta.get("tool_calls") or []
                    if (c_piece or tc_deltas) and ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    if c_piece:
                        content_parts.append(str(c_piece))
                    for tc_d in tc_deltas:
                        idx = int(tc_d.get("index", 0))
                        slot = tool_call_accum.setdefault(idx, {"name": "", "arguments": ""})
                        fn_d = tc_d.get("function") or {}
                        if fn_d.get("name"):
                            slot["name"] += str(fn_d["name"])
                        if fn_d.get("arguments"):
                            slot["arguments"] += str(fn_d["arguments"])

            e2e_ms = (time.perf_counter() - t0) * 1000.0
            if ttft_ms is None:
                ttft_ms = e2e_ms

            reconstructed_tcs: List[Dict[str, Any]] = []
            for idx in sorted(tool_call_accum):
                raw_a = tool_call_accum[idx]["arguments"]
                try:
                    args_obj = json.loads(raw_a or "{}")
                except Exception:
                    args_obj = None  # invalid JSON arguments
                reconstructed_tcs.append({"name": tool_call_accum[idx]["name"], "arguments": args_obj})

            full_text = "".join(content_parts)
            proto_ok = verify_response_protocol(full_text, reconstructed_tcs)
            return {
                "ok": True,
                "e2e_ms": e2e_ms,
                "ttft_ms": ttft_ms,
                "protocol_valid": proto_ok,
            }
        except Exception as exc:
            last_err = str(exc)
            if attempt < 3:
                time.sleep(0.006 * (attempt + 1))

    return {
        "ok": False,
        "e2e_ms": (time.perf_counter() - t0) * 1000.0,
        "ttft_ms": None,
        "protocol_valid": False,
        "error": last_err,
    }


def run_serving_benchmark(
    base_url: str = "http://localhost:8000/v1",
    api_key: str = "EMPTY",
    model: str = "Qwen/Qwen3-8B",
    concurrency: int = 200,
    num_requests: int = 400,
    stream: bool = True,
    mock_local: bool = False,
    timeout_sec: float = 60.0,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Execute concurrent load test against H20 vLLM or local mock server and return structured report."""
    mock_server: Optional[_HighBacklogHTTPServer] = None
    mock_thread: Optional[threading.Thread] = None

    if mock_local:
        mock_server = _HighBacklogHTTPServer(("127.0.0.1", 0), _MockVLLMHandler)
        port = mock_server.server_address[1]
        base_url = f"http://127.0.0.1:{port}/v1"
        mock_thread = threading.Thread(target=mock_server.serve_forever, name="MockH20vLLM", daemon=True)
        mock_thread.start()

    try:
        endpoint = base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"

        workload = build_realistic_workload(num_requests=max(1, int(num_requests)))
        prefix_hit_est = estimate_prefix_cache_hit_rate(workload)

        workers = max(1, min(int(concurrency), len(workload)))
        t_wall_start = time.perf_counter()
        outcomes: List[Dict[str, Any]] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_send_one_request, endpoint, api_key, model, item, stream, timeout_sec)
                for item in workload
            ]
            for f in concurrent.futures.as_completed(futs):
                outcomes.append(f.result())

        wall_sec = max(1e-6, time.perf_counter() - t_wall_start)
    finally:
        if mock_server is not None:
            mock_server.shutdown()
            mock_server.server_close()
        if mock_thread is not None:
            mock_thread.join(timeout=2.0)

    ok_outcomes = [o for o in outcomes if o.get("ok")]
    valid_proto_outcomes = [o for o in ok_outcomes if o.get("protocol_valid")]

    latencies = sorted(float(o["e2e_ms"]) for o in ok_outcomes)
    ttfts = sorted(float(o["ttft_ms"]) for o in ok_outcomes if o.get("ttft_ms") is not None)

    total_n = max(1, len(outcomes))
    ok_n = len(ok_outcomes)
    valid_n = len(valid_proto_outcomes)

    report: Dict[str, Any] = {
        "mode": "mock_local" if mock_local else "live_vllm",
        "base_url": base_url,
        "model": model,
        "concurrency": int(concurrency),
        "total_requests": len(outcomes),
        "successful_requests": ok_n,
        "failed_requests": len(outcomes) - ok_n,
        "success_rate": round(ok_n / total_n, 4),
        "error_rate": round((len(outcomes) - ok_n) / total_n, 4),
        "wall_clock_sec": round(wall_sec, 4),
        "raw_req_per_sec": round(ok_n / wall_sec, 3),
        "effective_req_per_sec": round(valid_n / wall_sec, 3),
        "mean_ms": round(sum(latencies) / max(1, len(latencies)), 3) if latencies else 0.0,
        "p50_ms": _percentile(latencies, 50.0),
        "p90_ms": _percentile(latencies, 90.0),
        "p95_ms": _percentile(latencies, 95.0),
        "p99_ms": _percentile(latencies, 99.0),
        "ttft_p50_ms": _percentile(ttfts, 50.0),
        "ttft_p95_ms": _percentile(ttfts, 95.0),
        "protocol_valid_rate": round(valid_n / max(1, ok_n), 4) if ok_n > 0 else 0.0,
        "prefix_cache_est_hit_rate": prefix_hit_est,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="High-concurrency load tester for H20 vLLM Qwen3-8B serving")
    parser.add_argument("--base-url", default="http://localhost:8000/v1", help="OpenAI-compatible vLLM base URL")
    parser.add_argument("--api-key", default="EMPTY", help="API key (default: EMPTY)")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Served model name")
    parser.add_argument("--concurrency", type=int, default=200, help="Concurrent in-flight requests (default: 200)")
    parser.add_argument("--requests", type=int, default=400, help="Total requests to issue (default: 400)")
    parser.add_argument("--no-stream", action="store_true", help="Disable SSE streaming")
    parser.add_argument("--mock-local", action="store_true", help="Run against local multi-threaded mock SSE server")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-request timeout in seconds")
    parser.add_argument(
        "--output",
        default=str(ROOT_DIR / "data" / "serving_loadtest_report.json"),
        help="Path to write JSON load-test report",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    report = run_serving_benchmark(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        concurrency=args.concurrency,
        num_requests=args.requests,
        stream=not args.no_stream,
        mock_local=args.mock_local,
        timeout_sec=args.timeout,
        output_path=args.output,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
