"""Tier 1 (spec §4): MLX import isolation, enforced by AST + import smoke.

Only four files under ``src/brim`` may import ``mlx``/``mlx_lm``:

- ``backends/mlx_backend.py`` (M0 site; function-local only)
- ``backends/mlx_cache.py``
- ``backends/qwen_adapter.py``
- ``backends/mlx_engine.py``

Everything else — ``brim.engine.*``, ``brim.telemetry.*``,
``brim.config``, ``brim.cli``, ``brim.server.*`` — must import cleanly
on Debian 13 aarch64 with no MLX installed. ``backends/__init__.py``
must not eagerly import the MLX seam modules, and ``mlx_backend`` must
keep every MLX import inside functions (module-level import would break
Linux CI at collection time).
"""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "brim"
REPO = Path(__file__).resolve().parents[1]

# The ONLY sanctioned MLX import sites (spec §4).
PERMITTED_MLX_FILES = {
    "backends/mlx_backend.py",
    "backends/mlx_cache.py",
    "backends/qwen_adapter.py",
    "backends/mlx_engine.py",
}

MLX_SEAM_MODULES = (
    "brim.backends.mlx_backend",
    "brim.backends.mlx_cache",
    "brim.backends.qwen_adapter",
    "brim.backends.mlx_engine",
)

# The modules that REQUIRE MLX: they must never load transitively on a
# machine without it. (mlx_backend is MLX-free at import time and is
# imported deliberately by the smoke test above.)
MLX_REQUIRING_MODULES = (
    "brim.backends.mlx_cache",
    "brim.backends.qwen_adapter",
    "brim.backends.mlx_engine",
)

# Modules that must import WITHOUT MLX on this machine (import smoke).
MLX_FREE_IMPORT_MODULES = (
    "brim",
    "brim.config",
    "brim.cli",
    "brim.backends",
    "brim.backends.base",
    "brim.backends.mock",
    "brim.backends.mlx_backend",
    "brim.engine",
    "brim.engine.session",
    "brim.engine.worker",
    "brim.engine.cache_types",
    "brim.engine.cache_layout",
    "brim.engine.memory_ledger",
    "brim.engine.snapshot",
    "brim.engine.decode_scheduler",
    "brim.telemetry",
    "brim.telemetry.m1a_metrics",
    "brim.telemetry.macos_mem",
    "brim.telemetry.noop",
    "brim.server.app",
)


def _is_mlx_import(node: ast.AST) -> bool:
    """True for ``import mlx[.x]``, ``import mlx_lm``, ``from mlx...``."""
    if isinstance(node, ast.Import):
        return any(
            alias.name == "mlx"
            or alias.name == "mlx_lm"
            or alias.name.startswith("mlx.")
            or alias.name.startswith("mlx_lm.")
            for alias in node.names
        )
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        return (
            module == "mlx"
            or module == "mlx_lm"
            or module.startswith("mlx.")
            or module.startswith("mlx_lm.")
        )
    return False


def _iter_py_files() -> list[Path]:
    return sorted(p for p in SRC_ROOT.rglob("*.py"))


def test_every_source_file_exists():
    # Sanity: the AST walk below has real files to check (guards against
    # a path-layout change silently making the suite vacuous).
    files = _iter_py_files()
    assert len(files) >= 20, f"expected the brim package, found {len(files)} files"
    for permitted in PERMITTED_MLX_FILES:
        assert (SRC_ROOT / permitted).is_file(), f"missing {permitted}"


def test_only_sanctioned_files_import_mlx():
    violations: list[str] = []
    for path in _iter_py_files():
        rel = path.relative_to(SRC_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if any(_is_mlx_import(node) for node in ast.walk(tree)):
            if rel not in PERMITTED_MLX_FILES:
                violations.append(rel)
    assert not violations, (
        "files outside the sanctioned set import mlx/mlx_lm: "
        f"{violations} (spec §4: only {sorted(PERMITTED_MLX_FILES)})"
    )


def test_mlx_backend_has_no_module_level_mlx_import():
    # mlx_backend.py is permitted to import MLX, but only inside
    # functions: a module-level import would break Debian CI even though
    # nothing else imports mlx.
    path = SRC_ROOT / "backends" / "mlx_backend.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    top_level = [node for node in tree.body if _is_mlx_import(node)]
    assert not top_level, (
        "mlx_backend.py must import mlx/mlx_lm lazily (function-local), "
        "found module-level imports"
    )


def test_backends_package_init_imports_no_mlx_seam_modules():
    # backends/__init__.py must not eagerly import the MLX seam modules
    # (spec §4): importing brim.backends must stay MLX-free.
    path = SRC_ROOT / "backends" / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    seam_names = {name.rsplit(".", 1)[-1] for name in MLX_SEAM_MODULES}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in seam_names, (
                    f"backends/__init__.py imports {alias.name} eagerly"
                )
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                root = node.module.split(".")[0]
                assert root not in seam_names, (
                    f"backends/__init__.py imports from {node.module} eagerly"
                )


def test_all_public_modules_import_without_mlx():
    # Behavioral proof: on this Debian runner MLX is not installed, so a
    # successful import of every public module proves the isolation the
    # AST tests assert structurally.
    assert "mlx" not in sys.modules, "mlx unexpectedly importable/loaded"
    for module_name in MLX_FREE_IMPORT_MODULES:
        module = importlib.import_module(module_name)
        assert module is not None
    # And the MLX-requiring seam modules were never pulled in as a side
    # effect of importing any of the above.
    for seam in MLX_REQUIRING_MODULES:
        assert seam not in sys.modules, (
            f"{seam} was imported transitively — check for an eager import"
        )


def test_mlx_seam_modules_are_not_importable_here():
    # The complementary proof: the seam modules DO require MLX, so they
    # must fail to import on Debian. If they suddenly import cleanly,
    # either MLX appeared (fine, but the guard must be updated) or the
    # seam lost its MLX dependency.
    #
    # Stage B fix 3: the import attempt runs in a clean SUBPROCESS. In
    # the parent it succeeded on the macOS dev/Stage B machine (mlx
    # installed), dragging real mlx into ``sys.modules`` for the rest
    # of the run and failing the "mlx not in sys.modules" contracts in
    # ``test_platform.py`` (plain ``uv run pytest`` must exit 0 on both
    # Debian and macOS). The child isolates the probe everywhere.
    code = (
        "import importlib\n"
        "try:\n"
        "    importlib.import_module('brim.backends.mlx_cache')\n"
        "except ImportError:\n"
        "    print('absent')\n"
        "else:\n"
        "    print('importable')\n"
    )
    probe = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=REPO,
    )
    assert probe.returncode == 0, probe.stderr
    outcome = probe.stdout.strip()
    if outcome == "importable":
        pytest.skip("mlx is importable on this machine; Tier 2 owns these modules")
    assert outcome == "absent", probe.stdout
