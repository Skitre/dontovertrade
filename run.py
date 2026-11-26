#!/usr/bin/env python3
"""Root entrypoint for dontovertrade: Guardrailed Anti-Churn AI Perpetuals Workbench."""

from __future__ import annotations

import argparse
import sys

from alpha_solo.server.http_server import create_http_server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="dontovertrade: Single-User Guardrailed AI Perpetual Futures Skill-Harness Workbench"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument(
        "--db",
        default="data/alpha_solo.db",
        help="SQLite ledger database path, or ':memory:' (default: data/alpha_solo.db)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable external Binance Vision HTTP requests and use deterministic synthetic candles",
    )
    parser.add_argument(
        "--agent-mode",
        choices=("builtin", "byok"),
        default="builtin",
        help="Default AI engine mode on startup ('builtin' rule engine or 'byok' H20 vLLM / OpenAI)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    server = create_http_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        allow_network=not args.offline,
    )
    server.service.agent_mode = args.agent_mode
    bound_host, bound_port = server.server_address[:2]
    display_host = "127.0.0.1" if bound_host in {"0.0.0.0", ""} else bound_host
    url = f"http://{display_host}:{bound_port}"
    mode_label = "OFFLINE SYNTHETIC" if args.offline else "LIVE BINANCE VISION + FALLBACK"

    print("=" * 68, flush=True)
    print("  dontovertrade | Guardrailed Anti-Churn AI Perpetuals Cockpit", flush=True)
    print(f"  Cockpit URL : {url}", flush=True)
    print(f"  Market Feed : {mode_label}", flush=True)
    print(f"  SQLite DB   : {args.db}", flush=True)
    print("=" * 68, flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down AlphaTrader-Solo server...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
