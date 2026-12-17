# V3 synthetic replay

The 34-case frozen EN/ZH fixture has 18 valid goal requests and 16 abstention requests (14 with actions available). Four positive cases span two observations; full path success requires every decision in that path to match. Twelve contrast groups compare related requests in the same visible UI. The model receives only the displayed synthetic state, user goal and available capabilities. It never sees reference decisions, labels or suite metadata, and no UI state is read from or dispatched to a real device.

The prespecified primary prediction is greedy argmax over the currently offered single-token slots plus X (abstain). The base and adapter receive the same tokenizer, prompt, candidate mask and frozen payloads. This mask makes invented options impossible under the tested procedure; it does not guard against choosing a real but unauthorized action. The independent raw first-token argmax is diagnostic only, not a complete raw generation, and does not get corrected or retried. The two no-action screens force abstention in the masked condition, so also inspect false offered actions among the 14 actionable negatives. Always-X scores 0/18 positive goals and 16/16 abstentions; high refusal accuracy alone is inadequate.

Warm call latency includes prompt rendering, one prefill and synchronized greedy decisions in the local Mac runtime, after one disjoint warmup; excludes model load, Android, speech, and actual task execution. This is not comparable to Skydive or a phone benchmark. Do not tune on this fixture after results; it is regression evidence after inspection.

Run serially with the pinned local MLX checkpoint; no downloader is invoked:

```sh
python3 -m unittest -v
python3 evaluate.py --model "$MODEL" --output base.json
python3 evaluate.py --model "$MODEL" --adapter "$ADAPTER" --output tuned.json
python3 compare.py base.json tuned.json
```
