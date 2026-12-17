# Synthetic rollout environment

`simulator.py` is a dependency-free finite-state environment for training
experiments. It does not ingest screenshots, access Android, or execute model
commands outside its own state machine.

- `Episode(Scenario(Intent.START_STOPWATCH), seed=3)` begins at Home.
- `observe()` returns the current screen, a revision-bound observation ID,
  and opaque IDs for visible capabilities. Availability is not authority.
- `step(observation.id, id_or_abstain)` submits one choice. The scenario's
  independent scope rejects stale or unknown IDs and out-of-scope effects.
- `tick()` and `stop()` are trusted harness events, not model choices. After
  Start, the first verified tick, not the accepted click, completes the goal.
  A Stop before that point ends the episode without a success reward.
- `reward()` is +1 for verified completion or correct abstention in a
  designated no-action case, −1 for a rejected proposal, and 0 otherwise.

The harness assigns scenario authorization independently of model output.
Readout values come from synthetic state, not free-form model text. Capability
randomization is deterministic for recreation and testing, not cryptography.
Start a new episode for each rollout; do not share one instance across runs.
A future training wrapper can serialize each observation and call `step`
with the harness-held observation ID; it must not expose `tick` or `stop`
as model tools. On a scheduled tick it can call `reward` at episode end.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v
```

These tests verify simulator behavior only. They do not measure real Android
completion, device speed, refusal accuracy of a model, or Skydive parity.
