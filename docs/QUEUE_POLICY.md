# XPFlow queue policy

XPFlow orders pending attempts with one policy. The policy covers command-line submissions,
checkpoint watches, and retries. Each scheduler pass ranks the attempts that can currently
start and assigns any available GPUs in that order. Jobs that already started keep their GPU
assignment and run under the existing runtime guard.

## Work classes and base priority

| Class | Default | Applies to |
| --- | ---: | --- |
| `train` | 40 | First training attempt |
| `train_retry` | 30 | Training retry |
| `watch_eval` | 20 | Evaluation created by a checkpoint watch |
| `checkpoint_eval` | 20 | Evaluation submitted with a checkpoint, including older attempts without watch provenance |
| `eval` | 10 | Evaluation without a checkpoint |

Override any class in `auto_priorities` in the queue's `config.json`. Unspecified values use
the table above. Changing an automatic class priority applies to queued jobs at the next
scheduler pass. An explicit integer from 0 through 100, set on submission, by a checkpoint
watch, or by a queue update, supplies a fixed priority. A queue update wins over the value
recorded at submission. Setting a queued attempt to `auto` restores class-based priority.

A watch's `priority` applies to newly discovered checkpoints. Changing this value alone
does not re-enqueue already discovered content. Use a queue update for an existing evaluation.
A retry inherits an explicit priority, starts with a new submission time, and is released.

## Effective priority and total order

Let *b* be the class priority or the explicit job priority, *t₀* the attempt submission time,
*t* the current time sampled once per dispatch pass, and *A* the configured `aging_seconds`.

- For fixed priorities and for `A = 0`, the effective priority is *p = b*.
- For automatic jobs and `A > 0`, it is *p = min(100, b + floor(max(0, t − t₀) / A))*.

Queue age includes time spent held or waiting for dependencies. Aging defaults to disabled.
It lets older automatic work move across priority classes. With aging enabled, ties at 100
use FIFO, so a continuous stream of newer checkpoints cannot displace older eligible jobs
at the top score.

Sort ascending by the tuple *(−p, lane, time, t₀, attempt ID)*:

| Lane | Eligible entries for that lane | Time key |
| ---: | --- | --- |
| 0 | Evaluation with a readable checkpoint, except the top-score FIFO case above | Negative checkpoint modification time, so newest first |
| 1 | All other entries | Submission time, so oldest first |

Attempt ID breaks exact ties. A priority update changes a single entry and leaves the
submission time and the other entries intact.

## Eligibility and dispatch

A job may start if it is queued, released, uncancelled, has successful prerequisites, and
has a GPU in its allowed pool that meets the admission checks. Evaluation limits and disk
checks still apply. A higher priority does not override any of these conditions. XPFlow
skips ineligible jobs and considers the next one, so a blocked job in one pool does not hold
up another pool. Queue updates are limited to pending attempts. During worker startup, a
worker rechecks that the assignment is still based on the current queue settings for its
attempt before it takes the GPU.

`queue` shows pending jobs in policy order and moves held jobs and cancellation requests to
the end. Positions describe queue order, including released jobs that are waiting for
resources or dependencies. A displayed position is not a start-time estimate. The reason
field shows the last scheduler decision or an immediately visible hold/cancellation.

## Examples

```bash
python3 xpflow.py queue
python3 xpflow.py queue list --all
python3 xpflow.py queue update /path/to/attempt --priority 80
python3 xpflow.py queue update /path/to/attempt --hold
python3 xpflow.py queue update /path/to/attempt --release --priority auto
python3 xpflow.py submit --name urgent-eval --kind eval --cwd "$PWD" --priority 75 -- python3 evaluate.py
```

An example configuration that raises watched evaluations and gives automatic jobs one
priority point for every five minutes queued:

```json
{
  "auto_priorities": {"watch_eval": 35},
  "aging_seconds": 300
}
```
