# Changelog

## Unreleased

- gpux now lives at [fluxions-labs/gpux](https://github.com/fluxions-labs/gpux). Links in the documentation, the notebook and the package point there. gpux itself is unchanged.

## 1.0.2

- Rewritten README, now on the PyPI page too: a quick start, what a script needs for a race or for seeds, and what to expect from Kaggle's queue.
- Fixed a rare failure in the test suite. gpux itself works exactly as in 1.0.1.

## 1.0.1

- On PyPI as `gpux-cli`: `pipx install gpux-cli`. The command is still `gpux`. If you installed 1.0.0 from GitHub, run `pipx uninstall gpux` first.

## 1.0.0

- `gpux setup` offers to install the Colab and Kaggle command-line tools, so gpux itself is the only thing to install by hand.
- Ctrl-C now stops the Colab machine on Python 3.10 to 3.12 too. Before, gpux could exit and leave it running.
- Released under the MIT license.
- Lint, type checks, tests and the build run on every push.

## 0.2.0

- `gpux a.py b.py c.py` runs several scripts as a queue over both services.
- `gpux race ... --seeds N` repeats every job over seeds and shows the mean of the seeds that succeeded.
- Every run opens with how much Kaggle time is left. When a job would leave Kaggle under 3 hours and Colab is available, Colab goes first.
- `gpux resume <run-id>` continues a finished run from the files it saved: about 7 MB of them on Colab, 700 KB on Kaggle.
- `--pip` installs packages before the script starts, with its own time. A missing module is named in the report card.
- `--local` checks a script on your own computer first.

## 0.1.0

- Run a script on Colab or Kaggle, race several values of a setting on both, and see how the GPU was used.
- `setup`, `quota`, `check` and `clean`.
