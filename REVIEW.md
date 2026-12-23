# Reviewing gpux

## Reading order

1. `src/gpux/store.py`: the states an attempt can be in, and which moves are allowed. Everything else follows from this.
2. `src/gpux/remote.py`: the file sent to the service. The `WRAPPER` string runs remotely; the rest runs locally.
3. `src/gpux/backends.py`: start with `classify_push` and `classify_new`, then `run`, then `verify` and `release`.
4. `src/gpux/scheduler.py`: `run_job` is the fallback rule, `Race` is the shared queue.
5. `src/gpux/report.py`, `setup.py`, `cli.py`: what the user sees.
6. `tests/fakes/`: how each failure is simulated.

## Decisions worth questioning

| Decision | Why | Cost |
|---|---|---|
| Only a confirmed non-start may be retried | A lost reply does not mean a lost job | Some jobs stop that could safely have moved |
| Unfamiliar errors count as unknown | A wrong guess could run a job twice | A new kind of refusal needs a code change |
| Colab's 503 is unknown, not a refusal | The request may have reached the server | No automatic fallback when Colab is full |
| State is saved before each remote step | A crash cannot hide a running job | One extra disk write per step |
| The wrapper always exits 0 | Kaggle then publishes the files | The real exit code must come from gpux's own report |
| After a dropped connection, Colab must answer "that folder does not exist" twice, and the VM must be gone, before a retry | The wrapper makes the folder first, so its absence means the script never ran | A failed lookup stops the run instead of retrying |
| Leaving Kaggle's queue means deleting the notebook, after a last check that it is still queued | Kaggle's CLI has no cancel command | If Kaggle starts the job in the second or two between check and deletion, it might briefly run |
| Cleanup needs proof, never a name | Deleting is permanent | Some leftovers need a manual look |
| Official CLIs, not their APIs | They handle sign-in and tokens | Their messages can change, so versions are pinned in the docs |
| Resume carries files inside the script, bound by each service's script size (Colab 10 MB, Kaggle 1 MiB, measured) | Same path on both services; nothing new for `clean` to track. Kaggle would otherwise need a dataset per resume | About 7 MB of checkpoint on Colab, 700 KB on Kaggle |
| A resume is all or nothing, checked before any service is contacted | A job without a usable checkpoint would silently restart from zero | One unfinished job blocks the others |
| pip runs before the script's clock, with its own 10 minute budget and marker | The install must not eat the time limit, Colab's launch window or Kaggle's overhead | Every job with `--pip` asks Kaggle for 10 more minutes |
| A failed install is `setup_failed`, not retried elsewhere | The other service would most likely fail the same install, and a race would lose a worker | A package present on one service only needs `--on` |
| Kaggle keeps a 3 hour reserve when Colab can take the job | A race later in the week should still find Kaggle hours | Some jobs go to Colab when Kaggle could have taken them |
| Kaggle's balance is a snapshot for the first job only, re-read before each later one | In a queue, earlier jobs consume the hours the snapshot showed | One extra CLI call per Kaggle job |

## Known limits

- Kaggle deletes by name, so an edit made between the last check and the deletion is lost.
- A process that starts its own session escapes the time limit's cleanup. It ends when the machine does.
- If Colab creates a VM but its reply is lost, gpux can point at the likely VM but will not stop it.
- GPU use is sampled four times a second, so a very short burst can still be missed.
- `resume` reuses the script as it was when the run started; editing the file does not change what is resumed.
- An oversized script fails silently on Colab: the kernel never answers, and gpux reports an unclear launch after its window. The size check before sending is what prevents that; the limits are measured, not documented by Google or Kaggle, and could change.
- The import warning knows a fixed list of preinstalled packages; it can miss or over-warn when the services change.

## Questions an interviewer might ask

1. A submission times out. Why not just retry it? What would make retrying safe? *(Look up idempotency keys.)*
2. What is the difference between "at most once" and "at least once"? Which does gpux choose, and where?
3. gpux is killed right after Kaggle accepts a job. Walk through what happens on the next `gpux check`.
4. Why does `Store.save` write a temporary file, then rename it, then sync the folder?
5. In a race, why must an idle service wait while the other is busy, even though the queue is empty?
6. Why does the wrapper start the script in its own process group?
7. Why is the source hash not enough to prove that a notebook is safe to delete?
8. Two GPUs on two services: why does a race get faster but a single training run does not?
