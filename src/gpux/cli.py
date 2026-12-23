"""The gpux command."""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from pathlib import Path

from . import __version__, preflight, scheduler, setup
from .backends import ServiceProblem
from .store import Store

MAX_TIME_LIMIT = 6 * 3600

EXIT_CODES = """\
exit codes:
  the script's own code when it ran (128 + signal if it was killed)
  124  the time limit was reached
  125  the job never started
  123  pending, unclear, or its result or files are not here yet; see gpux check
"""


def seconds(text: str) -> int:
    found = re.fullmatch(r"(\d+)(s|m|h)", text)
    if not found or int(found.group(1)) == 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a time. Use 90s, 30m or 2h")
    return int(found.group(1)) * {"s": 1, "m": 60, "h": 3600}[found.group(2)]


def time_limit(text: str) -> int:
    value = seconds(text)
    if value > MAX_TIME_LIMIT:
        raise argparse.ArgumentTypeError("the longest time limit is 6h")
    return value


def setting(text: str) -> tuple[str, str]:
    name, equals, value = text.partition("=")
    if not equals or not re.fullmatch(r"[A-Za-z_]\w*", name):
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=VALUE")
    return name, value


def seeds(text: str) -> int:
    if not text.isdigit() or int(text) < 2:
        raise argparse.ArgumentTypeError("--seeds needs a whole number of 2 or more")
    return int(text)


def sweep(text: str) -> tuple[str, list[str]]:
    name, equals, values = text.partition("=")
    parts = [v.strip() for v in values.split(",")]
    if not equals or not re.fullmatch(r"[A-Za-z][\w-]*", name) or not all(parts):
        raise argparse.ArgumentTypeError(f"{text!r} is not like lr=0.1,0.01")
    if len(set(parts)) < len(parts):
        raise argparse.ArgumentTypeError(f"{text!r} repeats a value")
    return name, parts


def add_job_options(p: argparse.ArgumentParser, many: bool = False) -> None:
    if many:
        p.add_argument("scripts", nargs="+", metavar="script",
                       help="Python files on this computer. Several run as a queue, shared between both services")
    else:
        p.add_argument("script", help="a Python file on this computer")
    p.add_argument("--on", choices=["auto", "kaggle", "colab"], default="auto",
                   help="where to run (default: auto, which tries Kaggle's free hours first)")
    p.add_argument("--cpu", action="store_true", help="do not ask for a GPU")
    p.add_argument("--time-limit", type=time_limit, default=1800, metavar="TIME",
                   help="how long the script itself may run, not counting queueing or setup (default: 30m, at most 6h)")
    p.add_argument("--queue-limit", type=seconds, default=1200, metavar="TIME",
                   help="how long to wait in Kaggle's queue before leaving the job pending (default: 20m)")
    p.add_argument("--env", type=setting, action="append", default=[], metavar="NAME=VALUE",
                   help="ordinary settings such as SEED=1. Never secrets: Kaggle and Colab's tool both save them")
    p.add_argument("--pip", type=preflight.requirement, action="append", default=[], metavar="PACKAGE",
                   help="install a package there before the script starts, such as timm or timm==0.9")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpux",
        description="Run Python scripts on your own Colab and Kaggle GPUs.",
        epilog="`gpux train.py` is short for `gpux run train.py`.",
    )
    parser.add_argument("--version", action="version", version=f"gpux {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    commands.add_parser("setup", help="check sign-ins and fix what is missing")
    commands.add_parser("quota", help="show how much GPU time is left")
    p = commands.add_parser(
        "run", help="run a script on a GPU, or several scripts as a queue",
        usage="gpux run [options] script.py [more.py ...] [-- script arguments]",
        description="Files the script writes to its current folder come back to runs/.\n"
                    "Several scripts form a queue: both services take the next one as they free up.",
        epilog=EXIT_CODES + "with several scripts: 0 if every one succeeded, otherwise 1\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_job_options(p, many=True)
    p.add_argument("--local", action="store_true",
                   help="run the script on this computer for up to a minute instead, as a quick check")
    p = commands.add_parser(
        "race", help="try several values of one setting, or several seeds, on both services at once",
        usage="gpux race [options] script.py [lr=0.1,0.01] [--seeds N] [-- script arguments]",
        description="Each value becomes one job, passed to the script as --lr 0.1 and so on.\n"
                    "--seeds N repeats every job with --seed 0, --seed 1, ... and shows the mean.\n"
                    'Print "GPUX_METRIC accuracy=0.97" in the script to compare results.',
        epilog="exit codes: 0 if every job succeeded, otherwise 1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_job_options(p)
    p.add_argument("sweep", nargs="?", type=sweep, metavar="NAME=A,B,C", help="the values to try")
    p.add_argument("--vary", type=sweep, metavar="NAME=A,B,C", help="same as the positional form")
    p.add_argument("--seeds", type=seeds, metavar="N", help="run each job N times, as --seed 0 to --seed N-1")
    p = commands.add_parser(
        "resume", help="run a finished run again, starting from the files it saved",
        description="Each job starts with the files it wrote last time, so a script that saves\n"
                    "checkpoints continues where the time limit stopped it. The files travel inside the\n"
                    "script, so Colab takes about 7 MB of them and Kaggle about 700 KB; gpux checks first.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("run_id")
    p.add_argument("--on", choices=["auto", "kaggle", "colab"], help="where to run (default: as the run was)")
    p.add_argument("--time-limit", type=time_limit, metavar="TIME", help="a new time limit for the script")
    p.add_argument("--pip", type=preflight.requirement, action="append", default=[], metavar="PACKAGE",
                   help="install another package there, besides those of the original run")
    p.add_argument("--incomplete", action="store_true",
                   help="continue even if some of the run's files never came back (packing skipped them)")
    p = commands.add_parser("check", help="look again at unfinished runs, without starting anything")
    p.add_argument("run_id", nargs="?")
    p = commands.add_parser("clean", help="remove VMs and notebooks that gpux can prove it created")
    p.add_argument("run_id", nargs="?")
    p.add_argument("--yes", action="store_true", help="do not ask before removing")
    p.add_argument("--forget", action="store_true",
                   help="with a run ID: stop tracking submissions that were never confirmed. Removes nothing")
    return parser


def load_script(parser: argparse.ArgumentParser, path: str) -> str:
    """Catch simple mistakes here, before they cost any GPU time."""
    file = Path(path)
    if not file.is_file():
        parser.error(f"there is no file called {path}")
    if file.suffix != ".py":
        parser.error(f"{path} is not a .py file")
    try:
        source = file.read_text(encoding="utf-8")
        compile(source, path, "exec")
    except SyntaxError as e:
        parser.error(f"{path} has a syntax error on line {e.lineno}: {e.msg}. Nothing was submitted")
    except ValueError as e:
        parser.error(f"{path} cannot be read as Python: {e}")
    return source


def make_job(parser: argparse.ArgumentParser, args: argparse.Namespace, extra: list[str], script: str) -> scheduler.Job:
    source = load_script(parser, script)
    preflight.warn(source, args.pip, scheduler.say)
    return scheduler.Job(
        script=script, source=source, args=extra, env=dict(args.env),
        need_gpu=not args.cpu, time_limit=args.time_limit, queue_limit=args.queue_limit, pip=list(args.pip),
    )


def queue_labels(scripts: list[str]) -> list[str]:
    """File names, with a #2, #3 suffix when the same name appears twice."""
    labels: list[str] = []
    seen: dict[str, int] = {}
    for script in scripts:
        name = Path(script).name
        seen[name] = seen.get(name, 0) + 1
        labels.append(name if seen[name] == 1 else f"{name}#{seen[name]}")
    return labels


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]
    if argv and argv[0].endswith(".py"):
        argv.insert(0, "run")
    parser = build_parser()
    args = parser.parse_args(argv)
    if extra and args.command not in ("run", "race"):
        parser.error("script arguments after -- only make sense with run and race"
                     + ("; resume reuses the original ones" if args.command == "resume" else ""))
    if args.command == "race":
        if args.sweep is not None and args.vary is not None:
            parser.error("give the setting to vary once, not both as a positional and with --vary")
        if args.sweep is None and args.vary is None and args.seeds is None:
            parser.error("give a setting to vary or --seeds, for example: gpux race train.py lr=0.1,0.01")
        if args.seeds and (args.sweep or args.vary) and (args.sweep or args.vary)[0] == "seed":
            parser.error("--seeds already varies --seed; vary another setting or drop --seeds")

    if args.command == "run" and args.local:
        # Nothing is sent and no state is kept, so the store is never opened.
        if len(args.scripts) > 1:
            parser.error("--local checks one script at a time")
        return preflight.dry_run(make_job(parser, args, extra, args.scripts[0]), scheduler.say)

    store = Store()
    try:
        if args.command == "setup":
            return setup.setup(store)
        if args.command == "quota":
            return setup.quota(store)
        if args.command == "check":
            return scheduler.check(store, args.run_id)
        if args.command == "resume":
            services = None if args.on in (None, "auto") else [args.on]
            if args.on == "auto":
                services = ["kaggle", "colab"]
            return scheduler.resume(store, args.run_id, services, args.time_limit, args.pip, args.incomplete)
        if args.command == "clean":
            if args.forget and not args.run_id:
                parser.error("--forget needs a run ID")
            if args.forget:
                return scheduler.forget(store, args.run_id)
            return scheduler.clean(store, args.run_id, args.yes)
        if args.env:
            scheduler.say("--env values are saved by Kaggle and in Colab's local history, so never put secrets there")
        services = ["kaggle", "colab"] if args.on == "auto" else [args.on]
        if args.command == "race":
            job = make_job(parser, args, extra, args.script)
            jobs = [job]
            if args.sweep or args.vary:
                name, values = args.sweep or args.vary
                jobs = [
                    dataclasses.replace(job, args=[*job.args, f"--{name}", v], label=f"{name}={v}") for v in values
                ]
            if args.seeds:
                jobs = [
                    dataclasses.replace(j, args=[*j.args, "--seed", str(i)], group=j.label, seed=i,
                                        label=f"{j.label} seed={i}".strip())
                    for j in jobs
                    for i in range(args.seeds)
                ]
            return scheduler.race(store, jobs, services)
        jobs = [make_job(parser, args, extra, script) for script in args.scripts]
        if len(jobs) == 1:
            return scheduler.run(store, jobs[0], services)
        for job, label in zip(jobs, queue_labels(args.scripts), strict=True):
            job.label = label
        return scheduler.race(store, jobs, services, kind="queue")
    except ServiceProblem as e:
        scheduler.say(str(e))
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        scheduler.remind(store)


if __name__ == "__main__":
    sys.exit(main())
