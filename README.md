![gpux comparing three learning rates on a Colab GPU](https://raw.githubusercontent.com/fluxions-labs/gpux/main/docs/demo.gif)

# gpux

**Run any Python script on a free GPU with one command.**

[![CI](https://github.com/fluxions-labs/gpux/actions/workflows/ci.yml/badge.svg)](https://github.com/fluxions-labs/gpux/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/gpux-cli)](https://pypi.org/project/gpux-cli/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/fluxions-labs/gpux/blob/main/LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fluxions-labs/gpux/blob/main/examples/try_gpux.ipynb)

`gpux` runs a single-file Python script on your own free Colab or Kaggle GPUs from the terminal. It streams logs, brings output files back to `runs/`, and reports how busy the GPU was.

## Install

Requires macOS or Linux, Python 3.10+, and [pipx](https://pipx.pypa.io).

```sh
pipx install gpux-cli && gpux setup
```

The PyPI package is `gpux-cli`; the command is `gpux` (the `gpux` package on PyPI is a different project). If `gpux` isn't found, run `pipx ensurepath` and open a new terminal.

`gpux setup` offers to install the Colab and Kaggle command-line tools and signs you in. Either service works alone.

- **Colab**: tick **Select all** on the Google permissions screen (`google-colab-cli`, Python 3.12+).
- **Kaggle**: verify your phone number in [Kaggle settings](https://www.kaggle.com/settings) to enable GPUs (`kaggle`, Python 3.11+).

The **Open in Colab** badge above runs a `--local` demo on the notebook's CPU, not a GPU.

## Quick start

Your script needs no changes to run. To compare runs, let it accept a flag and print a `GPUX_METRIC` line:

```python
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.01)
args = parser.parse_args()

accuracy = train(lr=args.lr)  # replace with your own training code
print(f"GPUX_METRIC accuracy={accuracy:.4f}")
```

Run one job, or race several values at once:

```sh
gpux train.py -- --lr 0.01
gpux race train.py lr=1,0.1,0.01
```

Output from racing [examples/digits.py](https://github.com/fluxions-labs/gpux/blob/main/examples/digits.py) with `lr=1,0.1,0.01 --on colab`:

```text
Job      Ran on  Time  accuracy  Result
-------  ------  ----  --------  --------
lr=1     Colab   19s   0.0781    finished
lr=0.1   Colab   19s   0.9798    finished
lr=0.01  Colab   17s   0.9824 *  finished
* best
```

To try it yourself, clone this repository and run `gpux examples/digits.py`.

## Features

- **No notebooks required**: run a local Python file on a free Colab or Kaggle GPU straight from your terminal.
- **Live logs and GPU stats**: watch output as it runs and get a report of GPU utilization and memory use.
- **Automatic file retrieval**: files written to the working directory come back to `runs/`.
- **Parallel experiments**: queue multiple scripts across both services, or race settings and seeds side by side.
- **Resumable runs**: restart a script with the files it saved, so it can continue from its own checkpoint.
- **Safe retries and cleanup**: jobs are sent again only when `gpux` is certain the first never started, and `gpux clean` asks before removing only what it can prove it created.

## Usage

| Command | What it does |
| --- | --- |
| `gpux train.py` | Run one script on a free GPU |
| `gpux train.py -- --epochs 5` | Pass arguments to the script |
| `gpux a.py b.py c.py` | Run a queue of scripts shared by Colab and Kaggle |
| `gpux race train.py lr=0.1,0.01` | Try several values at once, side by side |
| `gpux race train.py --seeds 5` | Repeat with `--seed 0` to `--seed 4` and report the mean (your script must accept `--seed`) |
| `gpux resume <run-id>` | Run it again, starting with the files it saved |
| `gpux train.py --pip timm` | Install a package on the remote machine first |
| `gpux train.py --local` | Run a quick check on your computer, with no GPU |
| `gpux quota` | Show Kaggle GPU hours and Colab compute units |
| `gpux check` | Revisit unfinished runs and recover results |
| `gpux clean` | Remove notebooks and VMs `gpux` can prove it created |

## How it works

```mermaid
flowchart LR
    S[Your script] --> G[gpux]
    G -->|official CLI| C[Colab GPU]
    G -->|official CLI| K[Kaggle GPU]
    C --> R[Logs, files and GPU report in runs/]
    K --> R
```

gpux uses the official Colab and Kaggle command-line tools, signed in to your own accounts. It sends your script to whichever service can take it, follows the logs, and downloads the results to `runs/` on your computer. With several jobs, both services work at once, each taking the next job when it is free.

## Good to know

- **A race does not speed up one run.** It runs separate jobs side by side.
- **Kaggle can queue.** After 2 minutes, gpux may offer to switch a single run to Colab. After 20 minutes it stops waiting, and `gpux check` collects the result later.
- **Secrets.** Never put secrets in your script or in `--env`. Values may be saved in provider notebooks or CLI history.
- **Resume size limits.** `gpux resume` restores about 7 MB of saved files on Colab and 700 KB on Kaggle (depends on compression). Your script has to load its own checkpoint.

<details>
<summary>Limits, quota, files and cleanup</summary>

- **Time limits.** `--time-limit` defaults to `30m` (up to `6h`). Package installation via `--pip` has a separate 10-minute limit. `--queue-limit` defaults to `20m`.
- **Quota routing.** `--on auto` prefers Kaggle unless the job would leave less than 3 hours of Kaggle quota (`GPUX_KAGGLE_RESERVE` in seconds). Colab may spend compute units if your account has a balance.
- **Output files.** Downloaded to `runs/<run-id>/<provider>/<attempt-id>/outputs/`, up to 500 MiB on Colab or 2 GiB on Kaggle. Put datasets in `/tmp` to keep them out of the bundle.
- **Local checks.** `--local` runs for up to a minute in `gpux`'s Python environment and skips package installation.
- **Resume details.** `gpux` caps the generated script (including compressed files) at 9.5 MB on Colab and 1 MB on Kaggle. Run `gpux resume` from the original project directory.
- **Cleanup.** `gpux clean` lists only resources it can verify it created and asks first. Kaggle cleanup deletes the notebook and its remote output. Use **Copy & Edit** on Kaggle first if you want to keep it. Use `gpux clean <run-id> --forget` to stop tracking an unconfirmed submission without deleting anything remotely.
- **State.** Run records default to `~/.local/state/gpux/`.
- **Exit codes.** Returns the script's exit code (`128 + signal` if killed), `123` if pending/unknown/results unavailable, `124` on time limit, `125` if never started. Queues and races exit `0` if all jobs succeed and `1` otherwise.

</details>

gpux is maintained by [Fluxions Labs](https://github.com/fluxions-labs).

## Contributing

See [CONTRIBUTING.md](https://github.com/fluxions-labs/gpux/blob/main/CONTRIBUTING.md) for setup and tests, which need no Colab or Kaggle account. Release history is in [CHANGELOG.md](https://github.com/fluxions-labs/gpux/blob/main/CHANGELOG.md).

## License

[MIT](https://github.com/fluxions-labs/gpux/blob/main/LICENSE)
