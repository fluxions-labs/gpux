"""Builds the single Python file that gpux sends to Colab or Kaggle.

The file carries the user's script inside it. On the remote machine it starts
the script as a normal `python` subprocess, enforces the time limit, watches
the GPU, packs up the files, and reports what happened.

Its report is authoritative. The wrapper itself always exits 0, because Kaggle
only publishes files reliably from a notebook that completed.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from typing import Any

SETUP = "GPUX_SETUP"  # installing packages; the script has not started
STARTED = "GPUX_STARTED"
NOT_STARTED = "GPUX_NOT_STARTED"
RESULT = "GPUX_RESULT"

TIME_LIMIT_CODE = 124
SETUP_LIMIT = 600  # seconds allowed for pip, before the script's own clock starts

# Where the wrapper works, and where it leaves outputs.zip and result.json.
FOLDERS = {
    "colab": ("/content/gpux/{id}", "/content/gpux/{id}/publish"),
    "kaggle": ("/tmp/gpux/{id}", "/kaggle/working"),
}

# Colab's CLI downloads each file whole, through memory.
MAX_OUTPUT_BYTES = {"colab": 500 * 1024**2, "kaggle": 2 * 1024**3}

# How large the whole script may be, in bytes, with a margin. Measured on
# 2026-12-23: Kaggle refuses a code file over 1 MiB (SaveKernel answers 400);
# Colab's exec never runs a file over 10,000,000 bytes (the kernel stays
# silent). Files carried by `gpux resume` travel inside the script, so they
# are bound by this too.
PAYLOAD_LIMIT = {"colab": 9_500_000, "kaggle": 1_000_000}


def build(
    *,
    attempt_id: str,
    service: str,
    script_name: str,
    source: str,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    time_limit: int = 1800,
    need_gpu: bool = True,
    folders: tuple[str, str] | None = None,
    kill_grace: float = 10,
    package_limit: float = 300,
    max_output_bytes: int | None = None,
    inputs: str = "",
    pip: list[str] | None = None,
    setup_limit: float = SETUP_LIMIT,
    check_size: bool = True,
) -> str:
    """`inputs` is a zip, base64 encoded (see pack_inputs); the wrapper unpacks
    it into the script's folder before the script starts. `check_size` is off
    only to measure a script that may be too large."""
    work, publish = folders or FOLDERS[service]
    config = {
        "attempt": attempt_id,
        "script_name": script_name,
        "source": source,
        "args": args or [],
        "env": env or {},
        "time_limit": time_limit,
        "need_gpu": need_gpu,
        "work": work.format(id=attempt_id),
        "publish": publish.format(id=attempt_id),
        "kill_grace": kill_grace,
        "package_limit": package_limit,
        "max_output_bytes": max_output_bytes or MAX_OUTPUT_BYTES[service],
        "pip": pip or [],
        "setup_limit": setup_limit,
    }
    encoded = base64.b64encode(json.dumps(config).encode()).decode()
    payload = (
        f"# Created by gpux. Attempt: {attempt_id}\n"
        f'GPUX_CONFIG = "{encoded}"\n'
        f'GPUX_INPUTS = "{inputs}"\n' + WRAPPER
    )
    size = len(payload.encode())
    if check_size and size > PAYLOAD_LIMIT[service]:
        raise ValueError(too_large(service, size))
    return payload


def too_large(service: str, size: int) -> str:
    limit = PAYLOAD_LIMIT[service]
    return f"the script would be {size / 1e6:.1f} MB; {service.capitalize()} takes at most {limit / 1e6:.1f} MB"


def pack_inputs(inputs: dict[str, bytes] | None) -> str:
    """A zip of small in-memory inputs, base64 encoded once. For files on
    disk use scheduler.pack_outputs, which streams and stops at a limit."""
    if not inputs:
        return ""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(inputs):
            z.writestr(name, inputs[name])
    return base64.b64encode(buffer.getvalue()).decode()


def source_hash(text: str) -> str:
    """Hash that ignores line endings and trailing blank space."""
    text = text.replace("\r\n", "\n").rstrip()
    return hashlib.sha256(text.encode()).hexdigest()


def find_marker(text: str, marker: str, attempt_id: str) -> dict[str, Any] | None:
    """Find a wrapper message for this attempt, ignoring lookalikes."""
    for line in reversed(text.splitlines()):
        start = line.find(marker + " {")
        if start < 0:
            continue
        try:
            data, _ = json.JSONDecoder().raw_decode(line[start + len(marker) + 1 :])
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("attempt") == attempt_id:
            return data
    return None


WRAPPER = r'''
def gpux_main(config, inputs):
    import base64, codecs, io, json, os, re, select, shutil, signal, subprocess
    import sys, threading, time, zipfile

    attempt = config["attempt"]
    work, publish = config["work"], config["publish"]
    out_dir = os.path.join(work, "out")

    seen = {"tail": "", "oom": False, "newline": True, "missing": ""}

    def emit(marker, data):
        data = dict(data, attempt=attempt)
        # A marker needs its own line, even after a progress bar.
        gap = "" if seen["newline"] else "\n"
        print(gap + marker + " " + json.dumps(data), flush=True)

    def write_json(name, data):
        path = os.path.join(publish, name)
        with open(path + ".tmp", "w") as f:
            json.dump(dict(data, attempt=attempt), f)
        os.replace(path + ".tmp", path)

    smi = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]

    def parse_gpu(line):
        parts = [p.strip() for p in line.split(",")]
        try:
            return parts[0], parts[1], float(parts[2]), float(parts[3]), float(parts[4])
        except (IndexError, ValueError):
            return None

    def has_gpu():
        try:
            text = subprocess.run(smi, capture_output=True, text=True, timeout=20, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return False
        return any(parse_gpu(line) for line in text.splitlines())

    os.makedirs(work, exist_ok=True)
    os.makedirs(publish, exist_ok=True)

    # Creating this file fails if it exists, so one attempt starts at most once.
    try:
        os.close(os.open(os.path.join(work, "claimed"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        print("gpux: this attempt already ran here, not starting it again", flush=True)
        return

    if config["need_gpu"] and not has_gpu():
        report = {"status": "not_started", "reason": "no_gpu"}
        write_json("result.json", report)
        emit("GPUX_NOT_STARTED", report)
        return

    # ---- install packages, before the clock starts ----
    if config["pip"]:
        emit("GPUX_SETUP", {"pip": config["pip"]})
        command = [sys.executable, "-m", "pip", "install", "-q", "--"] + config["pip"]
        if "GPUX_FAKE_PIP" in os.environ:  # tests only: imitate pip
            command = [sys.executable, "-c", FAKE_PIP, os.environ["GPUX_FAKE_PIP"]]
        lines, failed = [], ""
        try:
            # Its own process group, so a build step pip started cannot outlive
            # the deadline or keep the pipe open after pip itself has exited.
            pip = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
            )
        except OSError as e:
            pip, failed = None, "could not run pip: %s" % e
        if pip is not None:
            fd = pip.stdout.fileno()
            os.set_blocking(fd, False)
            deadline = time.monotonic() + config["setup_limit"]
            pipe_open = True

            def read_pip(wait):
                """Forward one chunk; False at end of file."""
                if select.select([fd], [], [], wait)[0]:
                    data = os.read(fd, 65536)
                    if not data:
                        return False
                    text = data.decode("utf-8", errors="replace")
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    seen["newline"] = text.endswith("\n")
                    lines.extend(text.splitlines())
                return True

            while pipe_open and time.monotonic() < deadline:
                pipe_open = read_pip(0.2)
                if pipe_open and pip.poll() is not None:
                    # pip has exited. Anything still writing is a child it left
                    # behind: drain for a moment, then stop waiting for it.
                    drain_by = time.monotonic() + 2
                    while pipe_open and time.monotonic() < min(drain_by, deadline):
                        pipe_open = read_pip(0.1)
                    break
            if time.monotonic() >= deadline and pip.poll() is None:
                failed = "pip did not finish within %d seconds" % config["setup_limit"]
            try:
                os.killpg(pip.pid, signal.SIGKILL)  # pip's leftovers, or pip itself on timeout
            except (ProcessLookupError, PermissionError):
                pass
            pip.wait()
            pip.stdout.close()
            if not failed and pip.returncode != 0:
                failed = "\n".join(lines[-3:]) or "pip exited with code %d" % pip.returncode
        if failed:
            report = {
                "status": "setup_failed", "reason": "pip", "detail": failed, "pip": config["pip"],
                "seconds": 0, "files": 0, "timed_out": False, "oom": False,
            }
            write_json("result.json", report)
            emit("GPUX_RESULT", report)
            return

    os.makedirs(out_dir, exist_ok=True)
    if inputs:
        # Files from an earlier run, placed where the script will look for them.
        root = os.path.realpath(out_dir)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(inputs))) as z:
            for member in z.infolist():
                target = os.path.realpath(os.path.join(out_dir, member.filename))
                if not member.is_dir() and target.startswith(root + os.sep):
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with z.open(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
    script_dir = os.path.join(work, "script")
    os.makedirs(script_dir, exist_ok=True)
    script = os.path.join(script_dir, config["script_name"])
    with open(script, "w", encoding="utf-8") as f:
        f.write(config["source"])

    env = dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    env.update(config["env"])
    env["GPUX_OUTPUT_DIR"] = out_dir

    # ---- watch the GPU in the background ----
    # One nvidia-smi reports every quarter second. Sampling less often misses
    # short bursts of work, and starting it anew each time would use the CPU.
    stats, done, monitor = {}, threading.Event(), []

    def watch():
        while not done.is_set():
            try:
                process = subprocess.Popen(
                    smi + ["-lms", "250"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
                )
            except OSError:
                return
            monitor[:] = [process]
            for line in process.stdout:
                sample = parse_gpu(line)
                if not sample or done.is_set():
                    continue
                index, name, util, used, total = sample
                s = stats.setdefault(index, {"name": name, "n": 0, "sum": 0, "max": 0, "peak": 0, "total": total})
                s["n"] += 1
                s["sum"] += util
                s["max"] = max(s["max"], util)
                s["peak"] = max(s["peak"], used)
            process.wait()
            done.wait(0.25)

    # ---- pass output through, noting metrics on the way ----
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    metrics = {}

    def forward(data, final=False):
        text = decoder.decode(data, final)
        if text:
            sys.stdout.write(text)
            sys.stdout.flush()
            seen["newline"] = text.endswith("\n")
        lines = (seen["tail"] + text).split("\n")
        seen["tail"] = "" if final else lines.pop()[-10000:]
        for line in lines:
            found = re.match(r"GPUX_METRIC\s+([\w.-]+)=(\S+)\s*$", line)
            if found:
                metrics[found.group(1)] = found.group(2)
            if "out of memory" in line.lower():
                seen["oom"] = True
            missing = re.search(r"No module named '([\w.]+)'", line)
            if missing:
                seen["missing"] = missing.group(1).split(".")[0]

    # ---- run the script ----
    started_at = time.time()
    write_json("started.json", {"started_at": started_at})
    emit("GPUX_STARTED", {"started_at": started_at})
    watcher = threading.Thread(target=watch, daemon=True)
    if config["need_gpu"]:
        watcher.start()

    begin = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-u", script] + config["args"],
        cwd=out_dir, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pipe = proc.stdout.fileno()
    os.set_blocking(pipe, False)

    def pump(wait):
        """Forward one chunk. False once every writer has closed the pipe."""
        ready, _, _ = select.select([pipe], [], [], wait)
        if ready:
            data = os.read(pipe, 65536)
            if not data:
                return False
            forward(data)
        return True

    def signal_group(sig):
        try:
            os.killpg(proc.pid, sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    pipe_open, timed_out, seconds = True, False, None
    try:
        while proc.poll() is None:
            if time.monotonic() - begin >= config["time_limit"]:
                timed_out = True
                break
            if pipe_open:
                pipe_open = pump(0.2)
            else:
                time.sleep(0.2)
        seconds = time.monotonic() - begin
    finally:
        # Runs after a normal exit too: workers must not outlive the script.
        if signal_group(signal.SIGTERM):
            stop_by = time.monotonic() + config["kill_grace"]
            while time.monotonic() < stop_by:
                proc.poll()
                if not signal_group(0):
                    break
                if pipe_open:
                    pipe_open = pump(0.1)
                else:
                    time.sleep(0.1)
            else:
                signal_group(signal.SIGKILL)
        proc.wait()
        done.set()

    drain_by = time.monotonic() + 5
    while pipe_open and time.monotonic() < drain_by:
        ready, _, _ = select.select([pipe], [], [], 0.2)
        if not ready:
            break
        pipe_open = pump(0)
    forward(b"", final=True)
    proc.stdout.close()
    if config["need_gpu"]:
        for process in monitor:
            process.terminate()
        watcher.join(5)

    code = proc.returncode
    if timed_out:
        code = 124
    elif code < 0:
        code = 128 - code

    # ---- pack the files, smallest first so checkpoints beat datasets ----
    skipped, packed = [], 0
    pack_by = time.monotonic() + config["package_limit"]
    files = []
    for folder, _, names in os.walk(out_dir):
        for name in names:
            path = os.path.join(folder, name)
            if os.path.isfile(path) and not os.path.islink(path):
                files.append((os.path.getsize(path), path))
    archive = os.path.join(publish, "outputs.zip")
    count = 0
    try:
        with zipfile.ZipFile(archive + ".tmp", "w", zipfile.ZIP_STORED, strict_timestamps=False) as z:
            for size, path in sorted(files):
                name = os.path.relpath(path, out_dir)
                if packed + size > config["max_output_bytes"] or time.monotonic() > pack_by:
                    skipped.append(name)
                    continue
                try:
                    z.write(path, name)
                except OSError:
                    skipped.append(name)
                    continue
                packed += size
                count += 1
        os.replace(archive + ".tmp", archive)
    except OSError as e:
        skipped.append("outputs.zip: %s" % e)

    result = {
        "status": "finished",
        "exit_code": code,
        "timed_out": timed_out,
        "started_at": started_at,
        "seconds": round(seconds, 2),
        "oom": seen["oom"],
        "metrics": metrics,
        "gpus": [
            {
                "name": s["name"],
                "avg_util": round(s["sum"] / s["n"], 1),
                "max_util": s["max"],
                "peak_mb": s["peak"],
                "total_mb": s["total"],
            }
            for _, s in sorted(dict(stats).items())
        ],
        "files": count,
        "skipped": skipped[:20],
        "complete": not skipped,
        "missing_module": seen["missing"],
    }
    write_json("result.json", result)
    emit("GPUX_RESULT", result)
    shutil.rmtree(script_dir, ignore_errors=True)


FAKE_PIP = """
import sys, time
mode = sys.argv[1]
if mode.startswith("slow:"):
    for i in range(int(mode[5:])):
        print("Collecting part", i, flush=True)
        time.sleep(1)
elif mode == "fail":
    print("ERROR: No matching distribution found for nosuchpkg")
    sys.exit(1)
elif mode.startswith("hang-child:"):
    import subprocess
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%s)" % mode[11:]])  # keeps our stdout
print("Successfully installed", flush=True)
"""

import base64 as _b64, json as _json
gpux_main(_json.loads(_b64.b64decode(GPUX_CONFIG)), GPUX_INPUTS)
'''
