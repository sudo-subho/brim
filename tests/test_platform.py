"""Platform boundary tests (spec §3, checklist items 1, 2, 24)."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

ALL_MODULES = [
    "brim",
    "brim.config",
    "brim.cli",
    "brim.backends.base",
    "brim.backends.mock",
    "brim.backends.mlx_backend",
    "brim.engine.session",
    "brim.engine.worker",
    "brim.server.schemas",
    "brim.server.sse",
    "brim.server.app",
    "brim.telemetry.base",
    "brim.telemetry.noop",
    "brim.telemetry.macos_mem",
]


def test_all_modules_import_without_mlx():
    for module in ALL_MODULES:
        importlib.import_module(module)
    assert "mlx" not in sys.modules
    assert "mlx_lm" not in sys.modules


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="Linux-CI-only: mlx IS installed on the macOS dev/Stage B machine",
)
def test_mlx_absent_from_environment():
    probe = subprocess.run(
        [sys.executable, "-c", "import importlib.util as u; "
         "print(u.find_spec('mlx') is not None)"],
        capture_output=True, text=True, cwd=REPO,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == "False", "mlx must NOT be installed on Debian CI"


def test_benchmark_module_importable_on_linux():
    # Addendum A1: benchmarks/m0_bench.py stays importable without mlx.
    spec = importlib.util.spec_from_file_location(
        "m0_bench", REPO / "benchmarks" / "m0_bench.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "mlx" not in sys.modules
    assert module.DEFAULT_PROMPT_CLASSES == "128,2048,7168"


def test_pyproject_keeps_mlx_behind_darwin_markers():
    import tomllib

    data = tomllib.loads((REPO / "pyproject.toml").read_text())
    base = data["project"]["dependencies"]
    assert not any("mlx" in dep for dep in base), "mlx must not be a base dep"
    macos = data["project"]["optional-dependencies"]["macos"]
    mlx_deps = [dep for dep in macos if "mlx" in dep]
    assert mlx_deps, "mlx must exist in the [macos] extra"
    for dep in mlx_deps:
        assert "platform_system == 'Darwin'" in dep, dep
    assert data["project"]["scripts"]["brim"] == "brim.cli:main"
    assert data["build-system"]["build-backend"] == "hatchling.build"


def test_cli_never_loads_mlx_with_mock_backend(make_harness):
    harness = make_harness()
    with harness.client() as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200
    assert "mlx" not in sys.modules
