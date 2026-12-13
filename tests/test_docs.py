"""The documentation must list every exported name and its code must run."""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "lrrkit",
    "lrrkit.subspace",
    "lrrkit.diagnostics",
    "lrrkit.stability",
    "lrrkit.models",
    "lrrkit.benchmarks",
    "lrrkit.visualization",
    "lrrkit.exceptions",
)


@pytest.mark.parametrize("module", MODULES)
def test_every_exported_name_is_in_the_api_reference(module):
    text = (ROOT / "docs" / "api.md").read_text()
    exported = importlib.import_module(module).__all__
    public = [name for name in exported if name != "__version__"]
    # A name is documented when it appears in prose in backticks or as the
    # start of a documented signature.
    missing = [name for name in public if f"`{name}`" not in text and f"{name}(" not in text]
    assert not missing, f"{module}: names missing from docs/api.md: {missing}"


def test_readme_code_blocks_run():
    readme = (ROOT / "README.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert len(blocks) >= 2
    completed = subprocess.run(
        [sys.executable, "-c", "\n".join(blocks)],
        capture_output=True,
        text=True,
        cwd="/",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
