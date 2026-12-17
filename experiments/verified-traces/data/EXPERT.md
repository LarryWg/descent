# V11 train-only synthetic experts

This isolated corpus contains 54 verified fictional workflows across six
domains: quarry, tide, pigment, weaving, steam, and dune. Each domain has
three unique objects and one navigation, metadata read, and reversible
local-selection objective per object. Forty-one of the 54 workflows took
more than one decision. These are distinct domain/effect/target goals built
from shared route and request templates, not independent real-device tasks
or general reasoning coverage.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v
PYTHONDONTWRITEBYTECODE=1 python3 generate.py --out regenerated
shasum -a 256 regenerated/{train.jsonl,trace_provenance.json,manifest.json}
```

The expert chooses scripted actions through a deterministic simulator. The
simulator independently checks the target view, exact read receipt or
committed selection receipt. An accepted proposal is not completion: read
and selection need a separate trusted harness event. Negative controls
reject wrong-target/no-scope/stale actions; withholding the event or
stopping before it earns no verification. The model never has access to
that event interface. No real device, paid service, teacher, or holdout was
consulted.

**Train data:** 270 rows, 135 action and 135 paired abstention. The eligible
A–E slots are balanced per language: 14 instances of each in English, 13
each in Chinese. Contrasts include Stop, negation, quotation, unknown
compound requests, and already-satisfied no-ops with real offered choices.
The simulator verifies unchanged state before accepting X. A–E are local
one-token slots; their order is controlled for training coverage, not a
deployment schedule.

**Provenance:** The separate JSON binds every training row to workflow,
transition evidence, or unchanged refusal; it is not a model input. The
data is wholly train-only: a fresh holdout must contain disjoint app
families, route/goal combinations and phrasing. Do not split by adjacent
rows, adjacent steps or paraphrase variants. The policy starts with the V3
single-letter contract and adds one explicit synthetic-only clause allowing
a necessary intermediate view change. Keep that instruction difference
visible when comparing policies or evaluating checkpoint transfer.

A successful training run on these traces is not delivery evidence.
Require an independent frozen evaluation and native Android state checks
for actual completion, Stop/revocation, false action proposals and
hardware latency before any app or weight release.

## Development split

`python3 generate_dev.py --out regenerated-dev` produces `valid.jsonl` and
separate provenance from board game and compass exhibits. The 18 dev goals
(14 multi-step) have 45 action rows and 45 paired no-ops. They reuse the
same engine, task grammar and exact effective policy on disjoint fictional
app families. That makes them development checks, not the independent
test or a substitute for the native acceptance gate.
