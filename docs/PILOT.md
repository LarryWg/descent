# Four-control pilot

Can a small language model select the current Android control ID from four tappable accessibility rows? Each synthetic example pairs a goal with shuffled rows and randomized single-digit IDs. The decoder supplies the JSON envelope and restricts choices to the four current IDs. It scores a single token per candidate.

Train on eight Clock and Settings goals. Evaluate on eight Files and Phone goals with eight randomized renderings each. Those 64 cases share just eight intents. Chance accuracy is 25%. No screenshots, real apps or user data are involved.

1. Evaluate the pinned Qwen2.5-1.5B-Instruct checkpoint with a newly initialized LoRA adapter.
2. Optimize cross entropy over valid actions for 24 batches of eight.
3. Continue for 24 batches using the exact expected reward of the one-step policy. The right tap earns one and every other tap earns zero. This contextual bandit has a known reward for every option. It does not test exploration or multi-step credit assignment.

Run the fixture checks with `python3 -m unittest -v tests.test_pilot`. Run `uvx modal run cloud.py` for one billable L4 job with an eight-minute function timeout. For an existing Runpod CUDA environment install the dependencies pinned in cloud.py and run `python pilot.py`. Both paths write results.json and adapters.zip in the current directory. Move previous outputs before rerunning. The recorded first run is stored separately in the benchmark directory.

## First Modal L4 run

In the [paired outcomes](../benchmarks/pilot.json), the base selected 19/64 correct IDs, SFT selected 53/64 and the reward update selected 55/64. Both additional successes came from missed-call history. All eight saved-number cases still failed. This single run cannot distinguish the effect of the reward objective from extra training. Neither adapter is ready for Pip.
