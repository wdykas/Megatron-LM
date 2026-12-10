# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Inference launchers keep mimalloc off huge pages before torch loads."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from megatron.inference.host_memory import keep_mimalloc_off_huge_pages

REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_VAR = "MIMALLOC_ARENA_EAGER_COMMIT"
LAUNCHERS = [
    "examples/inference/advanced/gpt_dynamic_inference.py",
    "examples/inference/launch_inference_server.py",
    "examples/inference/offline_inference.py",
    "tools/run_dynamic_text_generation_server.py",
    "tools/run_text_generation_server.py",
]


def test_sets_the_default(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    keep_mimalloc_off_huge_pages()
    assert os.environ[ENV_VAR] == "0"


def test_keeps_a_user_value(monkeypatch):
    monkeypatch.setenv(ENV_VAR, "1")
    keep_mimalloc_off_huge_pages()
    assert os.environ[ENV_VAR] == "1"


@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_launcher_sets_it_before_torch(launcher, tmp_path):
    """Run the launcher with a stand-in torch that reports the setting and exits.

    mimalloc reads its options when torch loads it, so the value has to be in the
    environment by the time the launcher first imports torch.
    """
    stub = tmp_path / "torch"
    stub.mkdir()
    (stub / "__init__.py").write_text(
        f"import os\nprint(os.environ.get({ENV_VAR!r}, 'unset'), flush=True)\nos._exit(0)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != ENV_VAR}
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(tmp_path), str(REPO_ROOT), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / launcher)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "0", result.stdout + result.stderr
