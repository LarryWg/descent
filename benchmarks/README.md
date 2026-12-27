# Replaying the Android results

Run the commands from the repository root with Python 3.11. They compare saved decisions without contacting a service. They do not run inference or touch a device.

## Paired comparisons

```sh
python3 compare.py benchmarks/base/start benchmarks/descent/start
python3 compare.py benchmarks/text-base/start benchmarks/text-descent/start
python3 compare.py benchmarks/text-descent/start benchmarks/descent/start
```

The first command compares the pinned Qwen model and Descent with screenshots. The second compares the same two models without screenshots. The third keeps the trained model fixed and adds screenshots. Each path ends in the stage key `start` inside that directory’s `metrics.json`.

The main result is the `blind` row of the first command.

```text
blind {'n': 800, 'correct': 655, 'wins': 80, 'losses': 22, 'episodes': 800, 'delta_95_pct_points': [4.75, 9.75]}
```

The models saw one decision per episode. Of the 655 correct decisions, 80 were wins over the base. The other 575 were correct for both. Adding the 22 decisions that only the base got right gives its score of 597. The remaining 123 were misses for both. The [scorer](../compare.py) checks that IDs and targets match, then resamples whole episodes 3,000 times to estimate the paired interval in percentage points.

| Row | What the model received |
| --- | --- |
| `blind` | The user goal on the [independent public tap set](../docs/DATA.md#blind-evaluation) |
| `goal`, `navigation` | The goal on separate tap and mixed-action sets, with some shared demonstrations |
| `instruction`, `navigation_step` | A human description of the next step, extra information for diagnosis |
| `device`, `terminal` | Recorded emulator screens during navigation or after reaching the destination |
| `dialogs`, `panels`, `consent` | Controlled decisions with paired requests or screen changes |

The files contain example IDs, targets, model choices and scores. A null prediction means stop. In a mixed action menu, index zero is a valid proposal. For a confidence breakdown, run `python3 compare.py benchmarks/descent/start --confidence 0.95`. The package analysis and single-run summaries described in the [evaluation guide](../docs/EVALUATION.md) require the original data.

## Device evidence

[Live results](live-summary.json) record the independent device checks, task outcomes and request counts. The [full report](../RESULTS.md#actual-pip-client) distinguishes Pip integration checks from standalone drivers. [Selection](selection.json) records the frozen settings and digests. [Training history](lineage.json) records the sequence of checkpoints. Paths under `runs/` in those records refer to the original experiment environment.

## Confirmation studies

These are separate experiments with synthetic requests. The links provide aggregate scores for inspection. Recomputing the full studies with their individual scoring commands requires the original local run bundles, including the selected adapters.

| Study | Evidence |
| --- | --- |
| [When to pause](../approval/RESULTS.md) | [Timing](confirmation/timing.json) · [Public tap comparison](confirmation/public.json) |
| [Populated forms](../confirmation/RESULTS.md) | [Forms](confirmation/forms.json) · [Challenge](confirmation/challenge.json) |
| [Name matching](../entry_check/RESULTS.md) | [Balanced checkpoint](confirmation/balanced.json) |
| [Separate timing and name checks](../authority/RESULTS.md) | [Two questions](confirmation/two-questions.json) · [Requiring agreement](confirmation/agreement.json) |
