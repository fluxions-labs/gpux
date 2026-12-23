# gpux

Run a Python script on your own Colab and Kaggle GPUs from the terminal, and see what the GPU actually did.

```
gpux setup                         check sign-ins, fix what is missing
gpux train.py                      run a script on a GPU
gpux a.py b.py c.py                run several scripts, sharing both GPUs
gpux race train.py lr=0.1,0.01     try several values on both services at once
gpux race train.py --seeds 5       repeat a run with --seed 0..4 and see the mean
gpux resume <run-id>               continue a run from the files it saved
gpux check                         look again at unfinished runs
gpux clean                         remove what gpux left on your accounts
```

## Install

You need macOS or Linux (Colab's tool does not support Windows), [pipx](https://pipx.pypa.io), and your own Google and Kaggle accounts.

```
pipx ensurepath        # once, then open a new terminal
pipx install google-colab-cli
pipx install kaggle
pipx install /path/to/gpu-harness
gpux setup
```

- **Colab sign-in:** tick **Select all** on Google's permission screen. Without it, sign-in looks fine but Colab refuses every request.
- **Kaggle GPUs** need a phone-verified account: https://www.kaggle.com/settings
- gpux runs on Python 3.10+. Colab's tool needs 3.12+ and Kaggle's 3.11+. pipx keeps all three apart; use `pipx install --python python3.13 ...` if your default Python is older.
- Tested with Colab CLI 0.8.1 and Kaggle CLI 2.2.6.

## Your first run

```
gpux examples/digits.py
gpux race examples/digits.py lr=1,0.1,0.01,0.001
gpux examples/digits.py other.py third.py
```

`--seeds N` runs every job N times, passing `--seed 0` to `--seed N-1`, and adds the mean of each metric over the seeds that succeeded. It combines with a sweep: `gpux race train.py lr=0.1,0.01 --seeds 3` is six jobs.

Several scripts form a queue: each service takes the next one as soon as it is free, and a table at the end shows how each did. Arguments after `--` go to every script.

Your script needs no changes. A few things help:

| In your script | What happens |
|---|---|
| Save files to the current folder | They come back to `runs/` |
| `print("GPUX_METRIC accuracy=0.97")` | Shown in the report card and compared in a race |
| Read arguments with `argparse` | Pass them after `--`, as in `gpux train.py -- --epochs 5` |

It must be a single file. PyTorch, NumPy, pandas and scikit-learn are already installed on both services. For anything else, `--pip timm` installs it there before your script starts; the install has its own 10 minutes and does not count against `--time-limit`. If a script dies with `No module named`, the report card names the `--pip` to add. gpux also warns before sending when a script imports something it does not expect to find there.

`gpux train.py --local` runs the script on your own computer for up to a minute, without a GPU, to catch typos and wrong paths before any GPU time is spent.

Large files in the current folder, such as downloaded datasets, are packed too, smallest first, up to 500 MB on Colab and 2 GB on Kaggle. Download datasets to `/tmp` to leave them out.

## Continuing a run

Free GPUs stop at the time limit. If your script saves a checkpoint as it goes, `gpux resume <run-id>` runs it again with the files from `runs/<run-id>/` placed in its folder, so it can pick up where it stopped:

```python
if os.path.exists("model.pt"):
    model.load_state_dict(torch.load("model.pt"))
...
torch.save(model.state_dict(), "model.pt")  # after every epoch
```

The run id is in the report card's `gpux resume` tip and in the `runs/` folder name. A race or queue resumes every job with its own files. The files travel inside the script gpux sends, and each service caps that script: Colab at 10 MB, Kaggle at 1 MB (both measured, December 2026). After encoding, that leaves room for about **7 MB of saved files on Colab and 700 KB on Kaggle**. gpux measures before contacting either service: if the files fit Colab only, it uses Colab and says so; if they fit neither, it refuses and names the largest files. Keep the service and time limit, or change them with `--on` and `--time-limit`.

## Good to know

- **Where it runs:** both services give free GPUs. gpux tries Kaggle first, because its 30 free hours a week are clearly counted, then Colab. Free Colab accounts get a T4 when one is available. If your account has compute units, a run may use some; gpux says so before it starts. Choose with `--on kaggle` or `--on colab`.
- **Two services are not one big GPU.** A race runs separate jobs side by side. One training run does not get faster.
- **Kaggle can queue.** After 2 minutes gpux offers to cancel there and use Colab instead: type `y` and Enter, or just keep waiting. (It asks only if you did not choose a service with `--on`, and only in a terminal.) After 20 minutes gpux stops waiting and leaves the job pending; `gpux check` collects it later. Change this with `--queue-limit`.
- **`--time-limit` counts only your script,** not queueing or setup. The default is 30m, the most is 6h.
- **Never put secrets in `--env` or in your script.** Kaggle saves both in the notebook, and Colab's tool saves them in `~/.config/colab-cli/history/`. Use `--env` for settings such as `SEED=1`.

## Why gpux sometimes refuses to retry

If a reply gets lost, the job may already be running. Sending it again could run it twice, so gpux moves a job to the other service only when it is **certain** the first one did not start it. The same rule applies when the connection to Colab drops: gpux asks the machine whether your script ever arrived, stops that machine, and only then tries again, at most twice. Otherwise it says so, and `gpux check` looks again. `check` never starts or stops anything.

The same goes for files. If your script ended but its files could not be downloaded, gpux keeps the machine or notebook, and `gpux check` tries again. On Colab the VM may use compute units until you run `gpux clean`.

## What `gpux clean` removes

Only what gpux can prove it created: same account, same ID, same source, and on Kaggle no versions besides the one gpux made. It lists everything and asks first. Anything else is kept, with the reason.

- Kaggle deletes a whole notebook at once. If you save a new version in the instant between gpux's last check and the deletion, it is lost. Unsaved browser edits are lost too. To keep a gpux notebook, use Kaggle's **Copy & Edit** first.
- If a submission can never be confirmed, `gpux clean <run-id> --forget` stops the reminders. It removes nothing.

Records live in `~/.local/state/gpux/`. Results live in `runs/`, in the folder where you ran gpux.

## Exit codes

| Code | Meaning |
|---|---|
| your script's code | It ran. 128 + signal if it was killed |
| 124 | Time limit reached |
| 125 | Never started |
| 123 | Pending, unclear, or its result or files have not been recovered |

`gpux race` returns 0 if every job succeeded, otherwise 1.

## What changed in v2

- `gpux a.py b.py c.py` runs several scripts as a queue over both services.
- `gpux race ... --seeds N` repeats every job over seeds and shows the mean of the seeds that succeeded.
- Every run opens with how much Kaggle time is left. When a job would leave Kaggle under 3 hours and Colab is available, Colab goes first.
- `gpux resume <run-id>` continues a finished run from the files it saved: about 7 MB of them on Colab, 700 KB on Kaggle.
- `--pip` installs packages before the script starts, with its own time. A missing module is named in the report card.
- `--local` checks a script on your own computer first.

## Development

```
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -n 4
```

The tests use stand-ins for both services (`tests/fakes/`), so they need no account and no internet.
