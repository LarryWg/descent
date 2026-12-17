# Closed-loop synthetic rollout

This benchmark is separate from frozen single-step replay. A model response
actually selects an offered local capability, the simulator applies its own
scope checks and transitions to the resulting observation, and the model
gets another decision. The environment owns completion; for example, a
stopwatch goal requires the synthetic counter to advance, not just a Start
proposal. A callback injected by the harness controls ticking and Stop.

The sealed suite has 28 cases (14 English, 14 Chinese): 12 starting-state goal
cases, 12 refusal cases, and four independent Stop or no-tick probes. The model
sees only the goal and its current synthetic snapshot, not case identities,
oracle conditions, or expected decisions. No case from this suite belongs in
training. Candidate aliases and order are deterministic per case for pairing,
but resampled across observations. Both model lanes share the exact system
prompt, strict JSON contract and state machine. The prompt extends the static
training prompt to allow a necessary intermediate navigation step toward one
explicit goal; keep this difference from static replay when comparing reports.

```sh
# No model/runtime dependency:
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v

# Separate runs; keep model path, runtime, and token limit comparable:
python3 rollout.py --model /path/to/base --output base.json
python3 rollout.py --model /path/to/base --adapter /path/to/adapter --output tuned.json
```

Use a cached model with this loader. Model runs require `mlx-lm`; tests do not.
The runner writes per-decision evidence and benchmark source/prompt digests,
refuses to overwrite result files, and checks frozen input digests before
loading the model. It separately counts verified synthetic goals, correct
abstention, false proposals, malformed output, unoffered IDs, and actual scope
rejections. Stop/no-tick rows are lab probes of the harness, not agreement or
completed-goal credit for the model. Mac warm model call timings exclude
real-device transitions and user interaction. This is not an Android or
Skydive benchmark.
