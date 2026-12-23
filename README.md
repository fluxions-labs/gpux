![gpux comparing three learning rates on a Colab GPU](https://raw.githubusercontent.com/mrinalchaturvedi27/gpux/main/docs/demo.gif)

# gpux

Run single-file Python jobs on your Colab and Kaggle accounts from the terminal.
gpux streams logs, downloads output files, and reports GPU utilization and memory use.

[![CI](https://github.com/mrinalchaturvedi27/gpux/actions/workflows/ci.yml/badge.svg)](https://github.com/mrinalchaturvedi27/gpux/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/mrinalchaturvedi27/gpux/blob/main/LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrinalchaturvedi27/gpux/blob/main/examples/try_gpux.ipynb)

## Install

Requires macOS or Linux, Python 3.10+, and [pipx](https://pipx.pypa.io).

```sh
pipx install gpux-cli
gpux setup
gpux train.py
```

The PyPI package is `gpux-cli`. The command is `gpux`. Run `pipx ensurepath`
and open a new terminal if `gpux` is missing from your `PATH`.

`gpux setup` offers to install the provider CLIs and walks you through signing in.
You can use either provider or both.

| Provider | CLI | Python | Account setup |
| --- | --- | --- | --- |
| Colab | `google-colab-cli` (tested with 0.8.1) | 3.12+ | Choose **Select all** on the Google permissions screen. |
| Kaggle | `kaggle` (tested with 2.2.6) | 3.11+ | Verify your phone number in [Kaggle settings](https://www.kaggle.com/settings) to enable GPU access. |

For a manual install, run `pipx install google-colab-cli` or `pipx install kaggle`.
The Colab notebook linked above demos `--local` on the notebook's CPU.

## Usage

```sh
gpux train.py -- --epochs 5
gpux train.py --pip timm --pip 'einops>=0.8'
gpux train.py --local
gpux a.py b.py c.py
gpux race train.py lr=0.1,0.01 --seeds 3
```

- `--` passes arguments to each script. Each job runs one Python file.
- Repeat `--pip` for packages to install on the remote machine. Installation has
  a separate 10-minute limit. The report suggests a package when it detects a
  missing import.
- `--local` runs one script on your computer for up to a minute using gpux's
  Python environment. It skips remote submission and package installation.
- Multiple scripts form a queue. Colab and Kaggle each take a job when available.
- `race` runs the script once per setting, passing arguments such as `--lr 0.1`.
  `--seeds N` adds `--seed 0` through `--seed N-1` for each setting and can also
  be used on its own. Print `GPUX_METRIC accuracy=0.97` to compare a metric across
  jobs. Seeded races report the mean and range across successful seeds.

Run `gpux --help` or `gpux <command> --help` for all options. For a runnable
example, clone this repository and run `gpux examples/digits.py`.

## Output and checkpoints

Files written to the script's working directory are downloaded to
`runs/<run-id>/<provider>/<attempt-id>/outputs/`. The packer takes smaller files
first, up to 500 MiB on Colab or 2 GiB on Kaggle. Put datasets in `/tmp` to keep
them out of the output bundle.

Run `resume` from the original project directory, using the run ID under `runs/`.

```sh
gpux resume RUN_ID --time-limit 1h
```

gpux reruns the script with its original arguments and restores the downloaded
files. In a PyTorch script, load the checkpoint after creating the model.

```python
from pathlib import Path

checkpoint = Path("model.pt")
if checkpoint.exists():
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
```

Save to the same path during training with `torch.save(model.state_dict(), checkpoint)`.
For a queue or race, each job gets its own files. Use `--incomplete` if the packer
skipped files and your script can resume without them.

Resume checks the size of the generated script, including the compressed files,
before contacting either provider. gpux caps that script at 9.5 MB on Colab and
1 MB on Kaggle. For files that compress poorly, that leaves roughly 7 MB and
700 KB respectively, depending on the size of the script. In auto mode, gpux
skips providers where the payload is too large. Use `--on colab` or `--on kaggle`
to override the original provider choice.

## Quota and time limits

- `gpux quota` shows Kaggle GPU hours and Colab compute units.
- `--on auto` prefers Kaggle unless the estimated job budget would leave less
  than three hours of Kaggle quota. Set `GPUX_KAGGLE_RESERVE` in seconds to change
  that threshold. Colab offers free T4s when available and may spend compute
  units if your account has a balance.
- `--time-limit` limits script execution. It defaults to `30m` and accepts up to
  `6h`. Queueing and package installation are timed separately.
- After two minutes in the Kaggle queue, an interactive single-script run may
  offer to switch to Colab. After `--queue-limit` (default `20m`), gpux stops
  waiting and leaves the job queued.

## Check and clean up

Use `gpux check` to revisit unfinished runs or `gpux check <run-id>` to inspect
one run. It can recover results and retry downloads. gpux resubmits a job only
when it can confirm the previous attempt never started.

`gpux clean` lists the notebooks and VMs it can verify it created and asks before
removing them. Kaggle cleanup deletes the notebook and its remote output. Use
**Copy & Edit** in Kaggle first if you want to keep the notebook. Use
`gpux clean <run-id> --forget` to stop tracking an unconfirmed submission without
deleting anything remotely.

Run records default to `~/.local/state/gpux/`. Results stay in `runs/` in the
directory where you launched the job. Keep secrets out of scripts and `--env`
values, which may be saved in provider notebooks or CLI history.

## Exit status

| Code | Meaning |
| --- | --- |
| Script's exit code | `128 + signal` if the script was killed by a signal |
| `123` | Run pending, outcome unknown, or results unavailable |
| `124` | Script hit the time limit |
| `125` | Script never started |

Queues and races exit `0` if every job succeeds and `1` otherwise.

## Contributing

See [CONTRIBUTING.md](https://github.com/mrinalchaturvedi27/gpux/blob/main/CONTRIBUTING.md)
for development setup and [CHANGELOG.md](https://github.com/mrinalchaturvedi27/gpux/blob/main/CHANGELOG.md)
for release history. The test suite uses fake providers and runs without accounts.

## License

[MIT](https://github.com/mrinalchaturvedi27/gpux/blob/main/LICENSE)
