"""What gpux tells the user after a run."""

from __future__ import annotations

import math
from pathlib import Path

from . import preflight
from . import store as st
from .store import Attempt

NEVER_STARTED = 125
UNRESOLVED = 123


def exit_code(attempt: Attempt | None) -> int:
    """The script's own code, or gpux's when there is no result to pass on."""
    if attempt is None or attempt.may_retry or attempt.launch == st.SETUP_FAILED:
        return NEVER_STARTED
    if attempt.launch == st.FINISHED:
        return int(attempt.outcome["exit_code"])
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
        r = attempt.outcome
        if r["timed_out"]:
            return "stopped at the time limit"
        return "finished" if r["exit_code"] == 0 else f"script exited with code {r['exit_code']}"
    if attempt.launch == st.SETUP_FAILED:
        return f"packages could not be installed ({attempt.detail})"
    if attempt.result and attempt.launch == st.STARTED:
        return f"script exited with code {attempt.result['exit_code']}, but {attempt.detail}"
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


def tip(result: dict, service: str, run_id: str = "") -> str:
    """The single most useful thing to say about how the GPU was used."""
    gpus = result["gpus"]
    if result["oom"]:
        return "The GPU ran out of memory. Halve the batch size and try again."
    if result["timed_out"]:
        if run_id:
            return f"Time ran out. If your script saves checkpoints, continue it with: gpux resume {run_id}"
        return "Time ran out. Save checkpoints as you go, or raise --time-limit."
    if result.get("missing_module"):
        name = result["missing_module"]
        return f"The script needs a package the GPU did not have: add --pip {preflight.PIP_NAMES.get(name, name)}"
    if result["exit_code"] != 0 or not gpus:
        return ""
    if all(g["max_util"] < 5 for g in gpus):
        if any(g["peak_mb"] > 50 for g in gpus):
            return "Your script put data on the GPU but used it only briefly."
        # Sampling can miss a short burst, so never claim the GPU did nothing.
        return "gpux saw no GPU work. Check that the model and data are on 'cuda'. Very short bursts can be missed."
    if result["seconds"] < 20:
        return "Too short to judge how well the GPU was used."
    busiest = max(gpus, key=lambda g: g["avg_util"])
    if busiest["peak_mb"] > 0.9 * busiest["total_mb"]:
        return "GPU memory was nearly full. A larger batch would probably fail."
    if busiest["avg_util"] < 40:
        return "The GPU was mostly waiting. Try a larger batch or more DataLoader workers."
    if len(gpus) > 1 and sum(g["max_util"] >= 5 for g in gpus) == 1:
        return f"{service.capitalize()} gave you {len(gpus)} GPUs and one sat idle. DistributedDataParallel can use both."
    return "The GPU was kept busy."


def card(attempt: Attempt, label: str) -> str:
    folder = Path(attempt.run_dir) / attempt.service / attempt.attempt_id
    if attempt.launch == st.SETUP_FAILED:
        rows = [
            ("Result", describe(attempt)), ("Ran on", label), ("Log", str(folder / "log.txt")),
            ("Tip", f"pip failed. Check the package name, or try it on your computer first: "
                    f"pip install {' '.join(attempt.pip)}"),
        ]
        return "\n".join(f"  {name:<8}{text}" for name, text in rows)
    r = attempt.outcome
    rows = [("Result", describe(attempt)), ("Ran on", label), ("Time", duration(r["seconds"]))]
    if attempt.resumed_from:
        rows.insert(1, ("From", f"run {attempt.resumed_from}"))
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
    advice = tip(r, attempt.service, attempt.run_id)
    if advice:
        rows.append(("Tip", advice))
    return "\n".join(f"  {name:<8}{text}" for name, text in rows)


def _best(name: str, values: dict[int, float]) -> int | None:
    """Row with the best value, when the metric's name says which way is better."""
    if len(values) < 2:
        return None
    if any(w in name.lower() for w in ("loss", "error", "err", "mse", "mae")):
        return min(values, key=lambda row: values[row])
    if any(w in name.lower() for w in ("acc", "f1", "auc", "score", "reward")):
        return max(values, key=lambda row: values[row])
    return None


def overlap(attempts: list[Attempt]) -> float:
    """Seconds during which scripts were running on two services at once."""
    spans = [
        (a.service, a.outcome["started_at"], a.outcome["started_at"] + a.outcome["seconds"])
        for a in attempts
        if a.launch == st.FINISHED
    ]
    return sum(
        max(0.0, min(e1, e2) - max(b1, b2))
        for s1, b1, e1 in spans
        for s2, b2, e2 in spans
        if s1 == "colab" and s2 == "kaggle"
    )


def race_table(results: list[tuple[str, Attempt | None]], kind: str = "race",
               plan: dict[str, tuple[str, int | None]] | None = None) -> str:
    """One row per job. Only a race marks the best value: in a queue the
    scripts differ, so a metric with the same name means different things."""
    finished = [a for _, a in results if a and a.launch == st.FINISHED]
    metrics = list(dict.fromkeys(m for a in finished for m in a.outcome["metrics"]))
    rows = [["Job", "Ran on", "Time", *metrics, "Result"]]
    for label, a in results:
        if a is None:
            rows.append([label, "-", "-", *("-" for _ in metrics), "not started"])
        elif a.launch == st.FINISHED:
            rows.append([label, a.service.capitalize(), duration(a.outcome["seconds"]),
                         *(a.outcome["metrics"].get(m, "-") for m in metrics), describe(a)])
        else:
            rows.append([label, a.service.capitalize(), "-", *("-" for _ in metrics), describe(a)])
    for column, name in enumerate(metrics, start=3):
        if kind != "race":
            break
        values = {}
        for i, row in enumerate(rows[1:], start=1):
            if exit_code(results[i - 1][1]) != 0:
                continue  # a job that failed cannot win
            try:
                value = float(row[column])
            except ValueError:
                continue
            if not math.isnan(value):
                values[i] = value
        best = _best(name, values)
        if best is not None:
            rows[best][column] += " *"
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    if any(" *" in c for r in rows for c in r):
        lines.append("* best")
    summary = seed_summary(results, metrics, plan) if plan else []
    if summary:
        lines += ["", *summary]
    together = overlap(finished)
    if together >= 1:
        lines.append(f"Both services were working at the same time for {duration(together)}.")
    return "\n".join(lines)


def seed_summary(results: list[tuple[str, Attempt | None]], metrics: list[str],
                 plan: dict[str, tuple[str, int | None]]) -> list[str]:
    """Mean of each metric over the seeds of one setting.

    `plan` says which jobs are seeds of which setting; labels are never
    parsed. Only seeds that succeeded count: a failing seed can print a metric
    just before it dies. Each cell shows how many did and the spread, and
    only a setting whose seeds all succeeded can be marked best.
    """
    if not metrics or not any(plan.get(label, ("", None))[1] is not None for label, _ in results):
        return []
    groups: dict[str, list[Attempt | None]] = {}
    for label, attempt in results:
        group, seed = plan.get(label, ("", None))
        if seed is not None:
            groups.setdefault(group or "all seeds", []).append(attempt)
    rows = [["Mean over seeds", *metrics]]
    complete: dict[int, dict[str, float]] = {}
    for name, attempts in groups.items():
        cells = [name]
        means = {}
        for metric in metrics:
            values = []
            for a in attempts:
                if a is None or exit_code(a) != 0:
                    continue
                try:
                    value = float(a.outcome["metrics"].get(metric, "nan"))
                except ValueError:
                    continue
                if math.isfinite(value):
                    values.append(value)
            if values:
                means[metric] = sum(values) / len(values)
                spread = f"; {min(values):.4g} to {max(values):.4g}" if len(values) > 1 else ""
                cells.append(f"{means[metric]:.4g} ({len(values)}/{len(attempts)}{spread})")
            else:
                cells.append(f"- (0/{len(attempts)})")
        good = sum(a is not None and exit_code(a) == 0 for a in attempts)
        if good == len(attempts):
            complete[len(rows)] = means
        rows.append(cells)
    for column, metric in enumerate(metrics, start=1):
        best = _best(metric, {i: m[metric] for i, m in complete.items() if metric in m})
        if best is not None:
            rows[best][column] += " *"
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return lines
