"""Shared by the fake CLIs. State lives in $FAKE_DIR; `scenario` picks a failure."""

import contextlib
import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ["FAKE_DIR"])


@contextlib.contextmanager
def state(name):
    path = ROOT / f"{name}.json"
    with open(ROOT / f"{name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else {}
        yield data
        # gpux may kill this process at any moment, so replace the file in one
        # step. A half-written one would break every later call.
        partial = ROOT / f"{name}.json.part"
        partial.write_text(json.dumps(data))
        partial.replace(path)


def scenario(key, default=None):
    path = ROOT / "scenario.json"
    return json.loads(path.read_text()).get(key, default) if path.exists() else default


def record(tool):
    with open(ROOT / "calls.log", "a") as f:
        f.write(json.dumps([tool, *sys.argv[1:]]) + "\n")


def attempt_of(source):
    return re.search(r"Attempt: (\w+)", source).group(1)


def folder(service, attempt):
    return ROOT / service / attempt


def execute(service, source, stdout):
    path = ROOT / f"{attempt_of(source)}.py"
    path.write_text(source)
    return subprocess.run([sys.executable, str(path)], stdout=stdout, stderr=subprocess.STDOUT)


def fail(text, code=1):
    print(text, file=sys.stderr)
    sys.exit(code)
