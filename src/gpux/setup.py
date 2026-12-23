"""`gpux setup` and `gpux quota`: what works, what is missing, how to fix it."""

from __future__ import annotations

import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import store as st
from .backends import TESTED_VERSIONS, Colab, Kaggle, NotInstalled, ServiceProblem
from .store import Store

PACKAGE = {"colab": "google-colab-cli", "kaggle": "kaggle"}
INSTALL = {name: f"pipx install {package}" for name, package in PACKAGE.items()}
NEEDS_PYTHON = {"colab": "3.12", "kaggle": "3.11"}
PYTHONS = ("python3.13", "python3.12", "python3.14")  # each is new enough for both
PHONE_FIX = "Kaggle gives GPUs only to phone-verified accounts: https://www.kaggle.com/settings"


@dataclass
class Health:
    service: str
    ready: bool = False
    lines: list[str] = field(default_factory=list)
    login: str = ""  # why a sign-in is needed, if it is
    missing: bool = False  # its command-line tool is not installed

    def good(self, text: str) -> None:
        self.lines.append(f"  ok    {text}")

    def note(self, text: str) -> None:
        self.lines.append(f"  note  {text}")

    def bad(self, text: str) -> None:
        self.lines.append(f"  FIX   {text}")


def kaggle_gpu_seen(store: Store) -> bool | None:
    """True if a GPU job has run, False if the last one got no GPU, else None."""
    for a in reversed(store.all()):
        if a.service == "kaggle" and a.need_gpu:
            if a.launch == st.NOT_STARTED:
                return False
            if a.launch == st.FINISHED:
                return True
    return None


def _version(backend, health: Health) -> None:
    version, tested = backend.tool.version(), TESTED_VERSIONS[backend.name]
    if version == tested:
        health.good(f"{backend.label} CLI {version}")
    else:
        health.note(f"{backend.label} CLI {version}; gpux was tested with {tested}")


def check_colab(store: Store) -> Health:
    health, colab = Health("colab"), Colab(store)
    try:
        _version(colab, health)
        _, missing = colab.whoami()
        if missing:
            health.login = "permissions are missing: " + ", ".join(missing)
            health.bad(f"signed in, but {health.login}")
            return health
        health.good("signed in, with the permissions gpux needs")
        health.ready = True
        units = colab.units()
        if units > 0:
            health.good(f"{units:.0f} compute units; GPU runs may use them")
        else:
            health.good("free account: T4 GPUs at no cost, when Colab has one to spare")
    except NotInstalled:
        health.missing = True
        health.bad(f"not installed. Run: {INSTALL['colab']}  (needs Python {NEEDS_PYTHON['colab']}+)")
    except ServiceProblem as e:
        if health.ready:
            health.note(str(e))
        else:
            health.login = str(e)
            health.bad(str(e))
    return health


def check_kaggle(store: Store) -> Health:
    health, kaggle = Health("kaggle"), Kaggle(store)
    try:
        _version(kaggle, health)
        quota = kaggle.quota()
        health.good(f"signed in as {kaggle.account()}")
        health.good(f"{quota['remaining']:.1f} of {quota['total']:.0f} GPU hours left this week")
        health.ready = True
        seen = kaggle_gpu_seen(store)
        if seen:
            health.good("GPU access works")
        elif seen is False:
            health.bad(f"the last job got no GPU. {PHONE_FIX}")
        else:
            # Quota is shown to every account, so it proves sign-in only.
            health.note("GPU access is not verified until your first GPU run")
    except NotInstalled:
        health.missing = True
        health.bad(f"not installed. Run: {INSTALL['kaggle']}  (needs Python {NEEDS_PYTHON['kaggle']}+)")
    except ServiceProblem as e:
        health.login = str(e)
        health.bad(str(e))
    return health


CHECKS = {"colab": check_colab, "kaggle": check_kaggle}


def check_all(store: Store) -> list[Health]:
    with ThreadPoolExecutor() as pool:
        jobs = [pool.submit(check, store) for check in CHECKS.values()]
        return [j.result() for j in jobs]


def show(health: Health) -> None:
    print(health.service.capitalize())
    print("\n".join(health.lines))
    print()


def _interactive(backend, *args: str) -> None:
    subprocess.run([backend.tool.path(), *args], check=False)


def sign_in(health: Health, store: Store) -> Health:
    if health.service == "colab":
        colab = Colab(store)
        print("Google will show a list of permissions. Tick 'Select all', or Colab will refuse")
        print("to run anything. Then paste the code back here.\n")
        colab.tool.run("logout")  # a sign-in without the permissions cannot be repaired
        _interactive(colab, "--config", str(store.colab_config), "sessions")
        return check_colab(store)
    _interactive(Kaggle(store), "auth", "login")
    return check_kaggle(store)


def install(service: str) -> bool:
    """Install one service's command-line tool with pipx, in its own space."""
    pipx = shutil.which("pipx")
    if not pipx:
        print("pipx is needed for this: https://pipx.pypa.io\n")
        return False
    command = [pipx, "install", PACKAGE[service]]
    python = next(filter(None, map(shutil.which, PYTHONS)), None)
    if python:  # pipx's own Python may be too old for these tools
        command += ["--python", python]
    done = subprocess.run(command, check=False).returncode == 0
    print()
    return done


def yes(question: str) -> bool:
    return input(f"{question} [Y/n] ").strip().lower() in ("", "y", "yes")


def setup(store: Store) -> int:
    results = check_all(store)
    for i, health in enumerate(results):
        show(health)
        if not sys.stdin.isatty():
            continue
        name = health.service.capitalize()
        if health.missing and yes(f"Install {name}'s command-line tool now?") and install(health.service):
            health = results[i] = CHECKS[health.service](store)
            show(health)
        if health.login and yes(f"Sign in to {name} now?"):
            results[i] = sign_in(health, store)
            show(results[i])
    ready = [h.service.capitalize() for h in results if h.ready]
    if not ready:
        print("Neither service is ready yet. Follow the FIX lines above, then run gpux setup again.")
        return 1
    print(f"Ready: {' and '.join(ready)}. Try: gpux train.py")
    return 0


def kaggle_line(q: dict) -> str:
    text = f"{q['remaining']:.1f} of {q['total']:.0f} GPU hours left this week"
    return f"{text}, resets {q['refresh'][:10]}" if q.get("refresh") else text


def colab_line(units: float) -> str:
    return f"{units:.0f} compute units left" if units > 0 else "free T4s, when one is available"


def quota(store: Store) -> int:
    def ask(work):
        try:
            return work()
        except ServiceProblem as e:
            return f"unavailable ({e})"

    with ThreadPoolExecutor() as pool:
        k = pool.submit(ask, lambda: kaggle_line(Kaggle(store).quota()))
        c = pool.submit(ask, lambda: colab_line(Colab(store).units()))
        print(f"Kaggle  {k.result()}\nColab   {c.result()}")
    return 0
