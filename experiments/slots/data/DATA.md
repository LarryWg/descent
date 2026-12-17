# Compact capability choices (v2)

A model makes exactly one proposal from the observation's shortlist:
`{"choice":"A"}` (an offered uppercase slot) or `{"choice":"abstain"}`.
The slot labels are regenerated for each observation and are not reusable Android action IDs. The host must resolve and validate any proposal in the current state, independent of model output.

With the pinned v1 synthetic train/dev files as input:

```sh
python3 convert.py --source path/to/synthetic-v1 --out ./generated
```

The converter preserves v1 shuffled capability order and replaces each candidate ID with its single-letter slot. It adds contrast examples where a question mentions a state change but calls only for reading or pointing, and negated instructions that require abstention. Train and dev retain disjoint app families: 796 train (456 choose / 340 abstain) and 172 dev (56 choose / 116 abstain). English and Chinese are balanced. Examples reuse wording in multiple layouts; they are not independent Android tasks. No benchmark fixtures, live screens, or device actions are involved.

`manifest.json` pins source, prompt, and output digests. Use `system.txt` with precisely the same compact JSON contract for the matched base/tuned comparison. Do not compare these development metrics as a fresh holdout.
