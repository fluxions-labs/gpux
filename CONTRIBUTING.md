# Contributing to gpux

You need Python 3.10+ on macOS or Linux. You do **not** need a Google or Kaggle account: the tests use stand-ins for both services.

## Set up

```
git clone https://github.com/mrinalchaturvedi27/gpux
cd gpux
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

## Check your change

```
.venv/bin/python -m pytest -n 4      # about a minute
.venv/bin/ruff check .
.venv/bin/mypy
```

CI runs the same three, on Linux and macOS.

## Find your way around

[REVIEW.md](REVIEW.md) gives a reading order and the reason behind each design decision. The stand-ins are `tests/fakes/colab` and `tests/fakes/kaggle`. A test picks a failure with `world.scenario(...)`; for example, `world.scenario(push="503")` makes Kaggle answer with a server error.

One rule matters more than the rest: **gpux sends a job again only when it is certain the first one never started.** If your change meets a reply it does not recognise, treat the outcome as unknown.

## Send a pull request

1. For anything bigger than a small fix, open an issue first so we can agree on the approach.
2. Branch from `main` and keep the change to one topic.
3. Add a test that fails without your change.
4. Say in the pull request what changed and why. If you tried it on the real services, say which.

New here? Look for issues labelled [good first issue](https://github.com/mrinalchaturvedi27/gpux/labels/good%20first%20issue).
