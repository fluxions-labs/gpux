"""What gpux tells the user after a run."""

from __future__ import annotations

from pathlib import Path

from . import store as st
from .store import Attempt

NEVER_STARTED = 125
UNRESOLVED = 123


def exit_code(attempt: Attempt | None) -> int:
    """The script's own code, or gpux's when there is no result to pass on."""
    if attempt is None or attempt.may_retry:
        return NEVER_STARTED
    if attempt.launch == st.FINISHED:
        return int(attempt.result["exit_code"])
    return UNRESOLVED


def duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m" if hours else f"{minutes}m {seconds}s"


def describe(attempt: Attempt) -> str:
    """One line on where an attempt stands."""
    if attempt.launch == st.FINISHED:
        r = attempt.result
        if r["timed_out"]:
            return "stopped at the time limit"
        return "finished" if r["exit_code"] == 0 else f"script exited with code {r['exit_code']}"
    words = {
        st.QUEUED: "waiting on Kaggle",
        st.STARTED: "running, or its result has not been collected",
        st.LAUNCH_UNKNOWN: "may or may not have started",
        st.LOST: "outcome could not be recovered",
        st.NOT_STARTED: "did not start",
        st.NOT_SENT: "script was never sent",
        st.SENDING: "being launched",
    }[attempt.launch]
    if attempt.submit == st.UNKNOWN:
        words = "submission unconfirmed; it may exist"
    elif attempt.submit == st.REJECTED:
        words = "refused, never started"
    return f"{words} ({attempt.detail})" if attempt.detail else words


def tip(result: dict, service: str) -> str:
    """The single most useful thing to say about how the GPU was used."""
    gpus = result["gpus"]
    if result["oom"]:
        return "The GPU ran out of memory. Halve the batch size and try again."
    if result["timed_out"]:
        return "Time ran out. Save checkpoints as you go, or raise --time-limit."
    if result["exit_code"] != 0 or not gpus:
        return ""
    if all(g["max_util"] < 5 for g in gpus):
        if result["seconds"] < 10:
            return "Too short to measure the GPU."
        return "The GPU did nothing. Move both the model and the data to 'cuda'."
    if result["seconds"] < 20:
        return "Too short to judge how well the GPU was used."
    if len(gpus) > 1 and sum(g["max_util"] >= 5 for g in gpus) == 1:
        return f"{service.capitalize()} gave you {len(gpus)} GPUs and one sat idle. DistributedDataParallel can use both."
    busiest = max(gpus, key=lambda g: g["avg_util"])
    if busiest["peak_mb"] > 0.9 * busiest["total_mb"]:
        return "GPU memory was nearly full. A larger batch would probably fail."
    if busiest["avg_util"] < 40:
        return "The GPU was mostly waiting. Try a larger batch or more DataLoader workers."
    return "The GPU was kept busy."


def card(attempt: Attempt, label: str) -> str:
    r = attempt.result
    folder = Path(attempt.run_dir) / attempt.service / attempt.attempt_id
    rows = [("Result", describe(attempt)), ("Ran on", label), ("Time", duration(r["seconds"]))]
    for g in r["gpus"]:
        rows.append((
            "GPU",
            f"{g['name']}: {g['avg_util']:.0f}% busy on average, "
            f"{g['peak_mb'] / 1024:.1f} of {g['total_mb'] / 1024:.0f} GB used at peak",
        ))
    rows += [("Metric", f"{k} = {v}") for k, v in r["metrics"].items()]
    if r.get("download_failed"):
        rows.append(("Files", "could not be downloaded"))
    elif r["files"]:
        rows.append(("Files", f"{r['files']} in {folder / 'outputs'}"))
    if r["skipped"]:
        rows.append(("Skipped", ", ".join(r["skipped"][:5]) + " (too large, or packing ran out of time)"))
    rows.append(("Log", str(folder / "log.txt")))
    advice = tip(r, attempt.service)
    if advice:
        rows.append(("Tip", advice))
    return "\n".join(f"  {name:<8}{text}" for name, text in rows)
