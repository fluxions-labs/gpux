"""These tests really run the wrapper, as a subprocess on this machine."""

import json
import os
import subprocess
import sys
import textwrap
import time
import zipfile

import pytest

from gpux import remote


@pytest.fixture
def run(tmp_path):
    def _run(source, *, attempt="abc123", gpu=None, need_gpu=False, repeat=1, smi="", **kw):
        folders = (str(tmp_path / "work" / "{id}"), str(tmp_path / "publish"))
        payload = remote.build(
            attempt_id=attempt, service="colab", script_name="train.py",
            source=textwrap.dedent(source), need_gpu=need_gpu, folders=folders,
            **{"kill_grace": 1, "time_limit": 60, **kw},
        )
        path = tmp_path / "payload.py"
        path.write_text(payload)
        env = dict(os.environ)
        if gpu or smi:
            bin_dir = tmp_path / "bin"
            bin_dir.mkdir(exist_ok=True)
            fake = bin_dir / "nvidia-smi"
            fake.write_text("#!/bin/sh\n" + "".join(f"echo '{g}'\n" for g in gpu or []) + smi)
            fake.chmod(0o755)
            env["PATH"] = f"{bin_dir}:{env['PATH']}"
        for _ in range(repeat):
            p = subprocess.run([sys.executable, path], capture_output=True, text=True, env=env, timeout=60)
        assert p.returncode == 0, p.stderr
        return p.stdout, remote.find_marker(p.stdout, remote.RESULT, attempt), tmp_path / "publish"

    return _run


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_arguments_env_and_main_guard(run):
    out, result, _ = run(
        """
        import os, sys
        if __name__ == "__main__":
            print("ARGS", sys.argv[1:], os.environ["SEED"])
        """,
        args=["--lr", "0.1", "a b", "it's"], env={"SEED": "7"},
    )
    assert """ARGS ['--lr', '0.1', 'a b', "it's"] 7""" in out
    assert result["exit_code"] == 0 and result["status"] == "finished"


def test_checkpoint_then_exit_7(run):
    _, result, publish = run(
        """
        import os, sys
        open("model.pt", "w").write("weights")
        os.makedirs(os.environ["GPUX_OUTPUT_DIR"] + "/sub")
        open(os.environ["GPUX_OUTPUT_DIR"] + "/sub/log.txt", "w").write("hi")
        sys.exit(7)
        """
    )
    assert result["exit_code"] == 7 and result["files"] == 2 and result["complete"]
    with zipfile.ZipFile(publish / "outputs.zip") as z:
        assert sorted(z.namelist()) == ["model.pt", "sub/log.txt"]
        assert z.read("model.pt") == b"weights"
    assert json.loads((publish / "result.json").read_text()) == result


def test_crash_and_signal_exit_codes(run):
    out, result, _ = run("raise ValueError('boom')")
    assert result["exit_code"] == 1 and "ValueError: boom" in out
    _, result, _ = run("import os; os.kill(os.getpid(), 9)", attempt="second")
    assert result["exit_code"] == 137


WORKERS = """
    import os, signal, subprocess, sys, time
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    code = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(300)"
    ps = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE) for _ in range(2)]
    for p in ps:
        p.stdout.readline()
    print("PIDS", os.getpid(), *[p.pid for p in ps], flush=True)
"""


def pids(out):
    line = next(l for l in out.splitlines() if l.startswith("PIDS"))
    return [int(p) for p in line.split()[1:]]


def test_time_limit_leaves_no_process_alive(run):
    begin = time.time()
    out, result, _ = run(WORKERS + "    time.sleep(300)\n", time_limit=3)
    assert result["timed_out"] and result["exit_code"] == remote.TIME_LIMIT_CODE
    assert time.time() - begin < 20
    time.sleep(0.5)
    assert len(pids(out)) == 3 and not [p for p in pids(out) if alive(p)]


def test_workers_do_not_outlive_a_normal_exit(run):
    out, result, _ = run(WORKERS + "    os._exit(0)\n")
    assert result["exit_code"] == 0 and not result["timed_out"]
    time.sleep(0.5)
    assert not [p for p in pids(out) if alive(p)]


def test_missing_gpu_is_reported_before_anything_starts(run, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    out, result, publish = run("print('SHOULD NOT RUN')", need_gpu=True)
    assert result is None and "SHOULD NOT RUN" not in out
    assert remote.find_marker(out, remote.STARTED, "abc123") is None
    assert remote.find_marker(out, remote.NOT_STARTED, "abc123")["reason"] == "no_gpu"
    assert json.loads((publish / "result.json").read_text())["status"] == "not_started"


def test_gpu_stats_are_kept_per_gpu(run):
    _, result, _ = run(
        "import time; time.sleep(1)", need_gpu=True,
        gpu=["0, Tesla T4, 90, 1000, 15360", "1, Tesla T4, 0, 3, 15360"],
    )
    assert [g["avg_util"] for g in result["gpus"]] == [90, 0]
    assert result["gpus"][0] == {"name": "Tesla T4", "avg_util": 90, "max_util": 90, "peak_mb": 1000, "total_mb": 15360}


def test_metrics_and_out_of_memory_are_noticed(run):
    _, result, _ = run(
        """
        print("GPUX_METRIC accuracy=0.5")
        print("GPUX_METRIC accuracy=0.97")
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
        """
    )
    assert result["metrics"] == {"accuracy": "0.97"} and result["oom"]


def test_started_marker_precedes_script_output(run):
    out, _, publish = run("print('HELLO')")
    assert out.index("GPUX_STARTED") < out.index("HELLO")
    assert json.loads((publish / "started.json").read_text())["attempt"] == "abc123"


def test_same_attempt_never_starts_twice(run):
    out, result, _ = run("print('HELLO')", repeat=2)
    assert "already ran" in out and "HELLO" not in out and result is None


def test_oversized_outputs_are_skipped_not_fatal(run):
    _, result, publish = run(
        "open('small', 'w').write('x'); open('big', 'w').write('x' * 5000)",
        max_output_bytes=1000,
    )
    assert result["skipped"] == ["big"] and not result["complete"]
    assert zipfile.ZipFile(publish / "outputs.zip").namelist() == ["small"]


def test_markers_from_other_attempts_are_ignored():
    text = 'GPUX_RESULT {"attempt": "mine", "exit_code": 3}\nGPUX_RESULT {"attempt": "fake", "exit_code": 0}\nGPUX_RESULT {broken'
    assert remote.find_marker(text, remote.RESULT, "mine")["exit_code"] == 3
    assert remote.find_marker(text, remote.RESULT, "other") is None


def test_hash_ignores_line_endings_only():
    assert remote.source_hash("a\nb\n") == remote.source_hash("a\r\nb")
    assert remote.source_hash("a\nb") != remote.source_hash("a\nc")


def test_marker_gets_its_own_line_after_a_progress_bar(run):
    out, result, _ = run("print('50%', end='')")
    assert "50%\nGPUX_RESULT" in out and result["exit_code"] == 0


STREAMING_SMI = """#!/bin/sh
case "$*" in *-lms*) ;; *) echo '0, Tesla T4, 0, 3, 15360'; exit;; esac
i=0
while :; do
  i=$((i+1)); util=0; [ $i -eq 4 ] && util=97
  echo "0, Tesla T4, $util, 300, 15360"; sleep 0.25
done
"""


def test_a_short_burst_is_seen_and_the_monitor_is_stopped(run, tmp_path):
    (tmp_path / "bin").mkdir()
    # `run` writes its own nvidia-smi, so hide a streaming one behind it.
    real = tmp_path / "bin" / "smi-stream"
    real.write_text(STREAMING_SMI)
    real.chmod(0o755)
    _, result, _ = run("import time; time.sleep(2)", need_gpu=True, smi=f'exec "{real}" "$@"')
    assert result["gpus"][0]["max_util"] == 97 and result["gpus"][0]["peak_mb"] == 300
    left = subprocess.run(["pgrep", "-f", str(real)], capture_output=True, text=True).stdout
    assert left == ""
