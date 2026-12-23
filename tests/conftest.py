import json
import os
import sys
from pathlib import Path

import pytest

from gpux import backends, remote
from gpux import store as st

FAKES = Path(__file__).parent / "fakes"


class World:
    """Both fake services, plus helpers to look inside them."""

    def __init__(self, root: Path):
        self.root = root
        self.store = st.Store(root / "state")
        self.kaggle = backends.Kaggle(self.store)
        self.colab = backends.Colab(self.store)
        self.said, self.logged = [], []

    def scenario(self, **kw):
        path = self.root / "fake" / "scenario.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **kw}))

    def remote_state(self, service):
        path = self.root / "fake" / f"{service}.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def set_remote_state(self, service, data):
        (self.root / "fake" / f"{service}.json").write_text(json.dumps(data))

    def calls(self, *words):
        path = self.root / "fake" / "calls.log"
        lines = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
        return [c for c in lines if all(w in c for w in words)]

    def attempt(self, service, source="print('HELLO')", **kw):
        backend = getattr(self, service)
        attempt_id = st.new_id()
        payload = remote.build(
            attempt_id=attempt_id, service=service, script_name="t.py", source=source,
            need_gpu=kw.get("need_gpu", True), kill_grace=1, time_limit=kw.get("time_limit", 30),
        )
        a = st.Attempt(
            attempt_id=attempt_id, run_id="run1", service=service, account=backend.account(),
            name=f"gpux-{attempt_id}", source_hash=remote.source_hash(payload),
            run_dir=str(self.root / "runs" / "run1"), **{"time_limit": 30, **kw},
        )
        self.store.save(a)
        return a, payload

    def run(self, service, source="print('HELLO')", **kw):
        a, payload = self.attempt(service, source, **kw)
        getattr(self, service).run(a, payload, self.said.append, self.logged.append)
        assert self.store.load(a.attempt_id) == a, "memory and disk disagree"
        return a


@pytest.fixture
def world(tmp_path, monkeypatch):
    fake = tmp_path / "fake"
    fake.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("colab", "kaggle"):
        # Run the fakes with this interpreter, whatever PATH says.
        (bin_dir / name).write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKES / name}" "$@"\n')
    (bin_dir / "nvidia-smi").write_text("#!/bin/sh\necho '0, Tesla T4, 80, 1000, 15360'\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("GPUX_STRICT_PATH", "1")
    monkeypatch.setenv("FAKE_DIR", str(fake))
    monkeypatch.setenv("GPUX_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("GPUX_POLL", "0.1")
    monkeypatch.setenv("GPUX_LAUNCH_WAIT", "3")
    monkeypatch.setenv("GPUX_LOCAL_EXTRA", "1")
    monkeypatch.setenv("GPUX_DROP_WAIT", "0.3")
    monkeypatch.setenv("GPUX_FAKE_PIP", "ok")  # never run the real pip from a test
    monkeypatch.setitem(remote.FOLDERS, "kaggle", (str(fake / "kaggle" / "{id}" / "work"), str(fake / "kaggle" / "{id}")))
    monkeypatch.setitem(remote.FOLDERS, "colab", (str(fake / "colab" / "{id}"), str(fake / "colab" / "{id}" / "publish")))
    return World(tmp_path)
