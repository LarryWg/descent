# Synthetic development data

This is a text-only choice-ranking fixture, not Android execution traces. Each row is an MLX-LM chat transcript: the shared policy, one JSON observation plus request, and exactly one JSON reply `{"choice":"opaque-id"}` or `{"choice":"abstain"}`.

| Split | Rows | Distinct request strings | Positive | Abstain | App families |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 756 | 202 | 432 | 324 | Calculator, Calendar, Music, Notes, Reader |
| Validation | 156 | 74 | 48 | 108 | Gallery, Recipe |

English and Simplified Chinese are balanced within each split. Every observation reassigns and shuffles candidate IDs. Task-specific wording and app families do not overlap across these two splits. A few generic Stop/refusal phrases recur intentionally; many row variants reuse wording. Counts are not claims of independent tasks. Synthetic apps and labels are not claims of supported production capabilities.

```sh
python3 generate.py --out ./generated
(cd ./generated && shasum -a 256 train.jsonl valid.jsonl)
```

The generator validates schema, target membership, blocked-snapshot abstention, unique observations, and split boundaries. Its defaults use a pinned prompt and fixed seeds; no dependencies besides Python 3.9+ are required. `manifest.json` records split hashes and strata. The separate Home/Clock/Files evaluation is not imported or generated here; never optimize on it and present it as an untouched test. Real Android authorization, execution, and end-state verification remain outside model output and outside these examples.
