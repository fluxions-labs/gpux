"""Checks that cost nothing: before a script is sent, or instead of sending it."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from . import remote

# A PEP 508 name, optional extras, optional version constraints. Nothing that
# pip could read as an option, a path or a URL.
REQUIREMENT = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
    r"(?:\[[A-Za-z0-9._,-]+\])?"
    r"(?:(?:[<>=!~]=?|===)[A-Za-z0-9.*+!<>=~,-]*)?$"
)

# Import name -> what to pip install, where they differ.
PIP_NAMES = {
    "cv2": "opencv-python",
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
}

# On both services today. Not a promise: a miss gives a warning, never a block.
PREINSTALLED = set(sys.stdlib_module_names) | {
    "torch", "torchvision", "torchaudio", "numpy", "pandas", "sklearn", "scipy", "matplotlib", "PIL",
    "cv2", "tqdm", "seaborn", "transformers", "xgboost", "lightgbm", "requests", "IPython", "google",
}


def requirement(text: str) -> str:
    """argparse type for --pip."""
    if not REQUIREMENT.match(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a package name like timm or timm==0.9")
    return text


def requirement_name(text: str) -> str:
    return re.split(r"[\[<>=!~]", text, maxsplit=1)[0]


def imports(source: str) -> set[str]:
    """Top-level names the script imports."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


def normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def unknown_imports(source: str, pip: list[str]) -> list[str]:
    """Imports that may not be installed on the services and are not in --pip."""
    covered = {normal(requirement_name(r)) for r in pip}
    return sorted(
        name for name in imports(source)
        if name not in PREINSTALLED
        and normal(name) not in covered
        and normal(PIP_NAMES.get(name, name)) not in covered
    )


def warn(source: str, pip: list[str], say: Callable[[str], None]) -> None:
    for name in unknown_imports(source, pip):
        package = PIP_NAMES.get(name, name)
        say(f"your script imports {name}, which may not be installed there. Add --pip {package} if it fails")


def dry_run(job, say: Callable[[str], None]) -> int:
    """Run the script on this computer, through the same wrapper, for up to a
    minute. Catches mistakes before any GPU time is spent. Touches no state."""
    limit = min(job.time_limit, 60)
    with tempfile.TemporaryDirectory(prefix="gpux-local-") as tmp:
        work, publish = str(Path(tmp, "work")), str(Path(tmp, "publish"))
        payload = remote.build(
            attempt_id="local", service="colab", script_name=Path(job.script).name, source=job.source,
            args=job.args, env=job.env, time_limit=limit, need_gpu=False, folders=(work, publish),
            kill_grace=2, inputs=job.inputs, check_size=False,  # nothing is uploaded, so no size limit applies
        )
        wrapper = Path(tmp, "wrapper.py")
        wrapper.write_text(payload, encoding="utf-8")
        say(f"running on this computer for a quick check, without a GPU, for up to {limit}s")
        proc = subprocess.Popen(
            [sys.executable, str(wrapper)], cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if not any(line.startswith(m) for m in (remote.STARTED, remote.RESULT, remote.NOT_STARTED, remote.SETUP)):
                print(line, end="", flush=True)
        proc.wait()
        try:
            result = json.loads(Path(publish, "result.json").read_text())
        except (OSError, ValueError):
            say("the check itself failed; nothing was learned about the script")
            return 1
    code = int(result["exit_code"])
    files = result["files"]
    if result["timed_out"]:
        say(f"stopped after {limit}s on purpose: that is the local check's limit, not a failure")
    else:
        say(f"the script exited with code {code}")
    say(f"it wrote {files} file{'s' * (files != 1)}" if files else "it wrote no files")
    if result.get("missing_module"):
        say("this was your computer, not a GPU. Packages missing here may exist on Colab and Kaggle")
    return 0 if result["timed_out"] else code
