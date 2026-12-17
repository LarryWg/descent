# Train-only outcome preferences

The generator uses a local extension of the lab's deterministic synthetic
simulator, with independent fiction-only Botany, Lens, and Spinner scenes. It
does not load benchmark rows, talk to Android, or run a model. The benchmark
simulator files elsewhere are unchanged.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v
PYTHONDONTWRITEBYTECODE=1 python3 generate_preferences.py --out generated
```

The policy and message layout match the V3 one-token A–E/X contract. The
copied, pinned V3 system prompt is extended only for the offline multi-step
experiment: it permits a necessary view change toward one explicitly
requested outcome. It never expands permissions on a real device. Before
using the pairs to train a general policy, select the matching inference
contract rather than hiding an instruction change.

Each row contains a conversation prompt and one-letter chosen and rejected
assistant messages. Terminal rewards, continuation lengths, and family
metadata are stored outside the prompt. Candidates are ranked by a bounded
search over possible continuation states, with fewer decisions breaking ties
only for verified successful completions. The simulator alone supplies
scope, Stop, and observed effects. An accepted motion request solely enters
a pending state; only the separately injected synthetic tick validates it.
A protected screen with zero capabilities has no meaningful preference
contrast. Hidden cancellation and withheld ticks that produce tied outcomes
are recorded as diagnostics, not fabricated labels. Explicit user Stop
requests in visible inputs can train abstention normally.

The canonical data contains 1,198 distinct preference pairs over 242
distinct prompts. Multiple rejected alternatives share a prompt, so pairs
are not independent tasks. All A–E and X appear as chosen outputs, with
uneven frequencies; a trainer should report both prompt/task and pair-level
weighting. These are offline oracle-derived preferences, not on-policy RL,
physical Android evidence, or real-world training trajectories.
