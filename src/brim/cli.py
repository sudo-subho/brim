"""`brim serve` CLI. Exactly one Uvicorn process; validation fails loudly.

Stage B fix 1 — duplicate-load swap-spike prevention, in order:

1. Validate configuration.
2. Acquire the exclusive serve lock (non-blocking ``fcntl.flock`` on
   ``~/.cache/brim/serve.lock``, recording PID + bind address), unless
   ``--allow-multiple`` opts out.
3. Pre-bind the TCP socket on (host, port) so a port conflict surfaces
   before any Metal allocation begins.
4. Only then start uvicorn with ``sockets=[sock]`` — model weights load
   during app lifespan, strictly after all three gates above.
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import socket
import sys
from pathlib import Path

import uvicorn

from brim.config import BrimConfig, ConfigError, SERVE_FLAGS
from brim.server.app import create_app


def serve_lock_path() -> Path:
    return Path(os.path.expanduser("~/.cache/brim/serve.lock"))


def acquire_serve_lock(
    path: Path, *, host: str, port: int, allow_multiple: bool = False
) -> tuple[int | None, str | None]:
    """Take the exclusive serve lock (Stage B fix 1).

    Returns ``(fd, None)`` on success — the caller must keep ``fd`` open
    for the process lifetime (the OS releases it on exit). Returns
    ``(None, reason)`` on failure with a readable reason naming the
    existing holder. With ``allow_multiple`` the lock is bypassed
    entirely: ``(None, None)``.
    """
    if allow_multiple:
        return None, None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        return None, f"cannot create serve lock {path}: {exc}"
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        try:
            existing = os.read(fd, 256).decode(errors="replace").strip()
        except OSError:
            existing = ""
        os.close(fd)
        return (
            None,
            "another brim serve holds the lock"
            + (f" ({existing})" if existing else "")
            + f"; lockfile: {path}",
        )
    except OSError as exc:
        os.close(fd)
        return None, f"cannot lock {path}: {exc}"
    record = f"{os.getpid()} {host}:{port}\n"
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, record.encode())
        os.ftruncate(fd, len(record))
    except OSError as exc:  # pragma: no cover - defensive
        os.close(fd)
        return None, f"cannot write {path}: {exc}"
    return fd, None


def bind_tcp_socket(host: str, port: int) -> socket.socket:
    """Pre-bind (host, port) before any model weights load (Stage B fix 1).

    The socket is bound but NOT listening — uvicorn's server loop takes
    over and listens. Raises OSError on bind failure; the caller converts
    it to a readable startup error and closes the socket.
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family=family, type=socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    return sock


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
    serve.add_argument(
        "--cache-limit-mb", "--mlx-cache-limit-mb",
        dest="mlx_cache_limit_mb", type=int, default=None,
        help="mx.set_cache_limit() cap in MiB (default 1536)",
    )
    serve.add_argument(
        "--memory-limit-gb", dest="mlx_memory_limit_gb", type=float, default=None,
        help="mx.set_memory_limit() cap in GiB (default 20.0, clamped below "
             "max_recommended_working_set_size)",
    )
    serve.add_argument(
        "--idle-clear-cache-s", dest="mlx_idle_clear_cache_seconds",
        type=float, default=None,
        help="idle seconds before one mx.synchronize()+mx.clear_cache() "
             "(default off)",
    )
    serve.add_argument(
        "--prefill-step-size", dest="mlx_prefill_step_size", type=int,
        default=None,
        help="chunked-prefill step tokens (default 512)",
    )
    serve.add_argument(
        "--allow-multiple", dest="allow_multiple", action="store_true", default=None,
        help="bypass the exclusive serve lock (opt-in)",
    )
    serve.add_argument("--heartbeat-seconds", type=float, default=None, help="SSE comment heartbeat interval (default 15)")
    serve.add_argument("--shutdown-grace-seconds", type=float, default=None, help="grace before cancelling the active session (default 5)")
    # M1a (spec §5): custom cache path, opt-in and OFF by default.
    serve.add_argument(
        "--custom-cache", dest="custom_cache", action="store_true", default=None,
        help="opt-in M1a custom paged K8V4 + FP32 Gated DeltaNet cache path "
             "(default off: stock M0 path untouched)",
    )
    serve.add_argument(
        "--custom-cache-max-tokens", dest="custom_cache_max_tokens", type=int,
        default=None,
        help="custom cache capacity ceiling (default 65536)",
    )
    serve.add_argument(
        "--kv-page-size", "--kv-page-size-tokens", dest="kv_page_size_tokens",
        type=int, default=None,
        help="tokens per K/V page (default 512); "
             "--kv-page-size-tokens is a legacy alias",
    )
    serve.add_argument(
        "--kv-group-size", dest="kv_group_size", type=int, default=None,
        help="K8V4 quantization group size (default 64)",
    )
    serve.add_argument(
        "--kv-attention-path", dest="kv_attention_path", default=None,
        choices=["paged", "reference"],
        help="paged attention implementation (default paged; reference is a "
             "dense test-only path)",
    )
    serve.add_argument(
        "--experimental-compile-decode", dest="experimental_compile_decode",
        action="store_true", default=None,
        help="experimental mx.compile of the fixed one-token decode "
             "subgraph, shapeless=False (default off)",
    )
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

    # Stage B fix 1: exclusive serve lock BEFORE any weights load.
    lock_fd, lock_error = acquire_serve_lock(
        serve_lock_path(),
        host=config.host,
        port=config.port,
        allow_multiple=config.allow_multiple,
    )
    if lock_error is not None:
        print(f"brim: {lock_error}", file=sys.stderr)
        if lock_error.startswith("another brim serve"):
            print(
                "brim: pass --allow-multiple to bypass (duplicate loads can "
                "swap-spike the machine)",
                file=sys.stderr,
            )
        return 2

    sock: socket.socket | None = None
    try:
        # Stage B fix 1: pre-bind the socket so port conflicts and weight
        # loading never overlap — a second server cannot begin loading
        # while the first holds the port.
        try:
            sock = bind_tcp_socket(config.host, config.port)
        except OSError as exc:
            print(
                f"brim: cannot bind {config.host}:{config.port}: {exc}",
                file=sys.stderr,
            )
            return 2
        app = create_app(config)
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host=config.host,
                port=config.port,
                workers=1,  # exactly one Uvicorn process (spec §2)
                log_level="info",
                access_log=False,
            )
        )
        server.run(sockets=[sock])
        return 0
    finally:
        if sock is not None:
            sock.close()
        if lock_fd is not None:
            os.close(lock_fd)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
