"""`brim serve` CLI. Exactly one Uvicorn process; validation fails loudly."""

from __future__ import annotations

import argparse
import logging
import sys

import uvicorn

from brim.config import BrimConfig, ConfigError, SERVE_FLAGS
from brim.server.app import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brim", description="brim — Apple Silicon local inference engine"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="serve the OpenAI-compatible API")
    serve.add_argument(
        "--backend", default=None, choices=["mock", "mlx"],
        help="backend: mock (Linux CI) or mlx (macOS)",
    )
    serve.add_argument("--host", default=None, help="bind address (default 127.0.0.1)")
    serve.add_argument("--port", type=int, default=None, help="bind port (default 8000)")
    serve.add_argument("--model", default=None, help="cached model path or pinned revision (required for mlx)")
    serve.add_argument("--max-active-sessions", type=int, default=None, help="must be 1 in M0")
    serve.add_argument("--max-queued-sessions", type=int, default=None, help="waiting sessions (default 8)")
    serve.add_argument("--session-buffer-events", type=int, default=None, help="bounded outbound events per session (default 64)")
    serve.add_argument("--max-request-bytes", type=int, default=None, help="reject larger bodies (default 1048576)")
    serve.add_argument("--max-context-tokens", type=int, default=None, help="prompt + output ceiling (default 8192)")
    serve.add_argument("--default-max-tokens", type=int, default=None, help="used when the request omits max_tokens (default 512)")
    serve.add_argument("--max-output-tokens", type=int, default=None, help="request-level upper bound (default 4096)")
    serve.add_argument("--mlx-cache-limit-mb", type=int, default=None, help="explicit mx.set_cache_limit() cap (default 1024)")
    serve.add_argument("--heartbeat-seconds", type=float, default=None, help="SSE comment heartbeat interval (default 15)")
    serve.add_argument("--shutdown-grace-seconds", type=float, default=None, help="grace before cancelling the active session (default 5)")
    return parser


def _apply_cli(config: BrimConfig, args: argparse.Namespace) -> None:
    for field, flag in SERVE_FLAGS.items():
        value = getattr(args, field, None)
        if value is not None:
            setattr(config, field, value)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "serve":  # pragma: no cover - argparse enforces
        parser.error("unknown command")

    config = BrimConfig()
    try:
        # Precedence: defaults < BRIM_* environment < explicit CLI flags.
        config.apply_env()
        _apply_cli(config, args)
        config.validate()
    except ConfigError as exc:
        print(f"brim: configuration error: {exc}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    app = create_app(config)
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        workers=1,  # exactly one Uvicorn process (spec §2)
        log_level="info",
        access_log=False,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
