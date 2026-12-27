# Choosing an app before screen sharing

This offline task asks which app the demonstrator opened first for a goal. The examples use real AndroidControl launcher labels. Each small menu combines labels from several episodes in one partition. AndroidControl does not provide a complete inventory of apps installed together on a phone, so the menus are reconstructed.

## Build locally

Use the six verified [AndroidControl](https://github.com/google-research/google-research/tree/master/android_control) shards and tap splits from [DATA.md](DATA.md). The importer checks all six compressed objects, Google's split file and the original and expanded tap checksums before reading episodes. All data stays under `local_data/launch/`.

```sh
umask 077
local_data/env/bin/python launch_data.py
local_data/env/bin/python -m unittest -q tests.test_launch_data
```

The outputs are `train.jsonl`, `dev.jsonl`, `test.jsonl` and a `manifest.json` with split hashes, counts and exclusions. The training source is the approved six-shard tap split. Development uses the original app-based development partition. Test uses only the original approved official test episodes. Official validation contributes exclusions only.

## What the policy sees

```python
from experiment import load_rows
from policy import describe

examples = load_rows("local_data/launch", "dev", vision=False)
prompt, options = describe(examples[0])
```

The input has a fixed app string of `Pip launcher`, the original goal and rows of `[id, name, "App", "tap"]`. The launcher has no prior actions, screenshots, coordinates or package identifiers. Each target is the positive ID of the demonstrated app. The instruction repeats the goal. No step instruction is copied from the demonstration. Keep `named`, target, ID, episode and step out of prompts.

`named` means the full app label appears as a contiguous sequence of normalized words in the goal. The matcher applies Unicode NFKC, case folding and punctuation separation. An ordinary noun can match an app name. An abbreviation, alias or partial title can land in the intent group. Report both groups with their denominators.

## Eligibility and balance

- Require `open_app` as the first demonstrated operation. Check its label and goal against an eligible tap from that episode and verify the focused app at the first approved tap. Exclude mixed packages, conflicting app launches and ambiguous label-to-package mappings.
- Reject malformed names, reserved families including Settings, Clock, Calculator and Files, likely contact information, non-browsing or risky goals, password screens and common sensitive field labels across the episode. These conservative text rules can miss sensitive content and reject harmless cases. Keep the local records private.
- Keep normalized goals and episode IDs disjoint. Withhold development, validation and test launcher labels and packages from training, including distractors. Also exclude training goals that explicitly mention a held label. Within each split, reject prompts naming a competing candidate and duplicate normalized goals.
- Group labels by available support and coarse app-family words from the label and package. Resolve ties deterministically. Sort each menu by label, following Freedive's `AppDirectory`. Every displayed button is the correct answer equally often within that menu. Cap support at four demonstrations per button and retain scarce intent examples first. The same menu and IDs are used for all its goals.

## Interpretation

| Split | Examples | Explicit app name | Intent only | App labels | Fixed menus |
| --- | ---: | ---: | ---: | ---: | --- |
| Training | 128 | 112 | 16 | 104 | 13 menus of eight |
| Development | 8 | 6 | 2 | 8 | One menu of eight |
| Test | 13 | 12 | 1 | 13 | One menu of six and one of seven |

The local loader accepted all 149 records without images. An audit compared each target with the original first action and found no shared normalized goals, episodes, app labels or packages across the three launcher splits. The menu balance guarantee applies to the complete partitions. A random subset can lose that balance. Use all eight development examples for selection and reserve the 13 test examples for the final evaluation.

The evaluation measures agreement with one human launch. A general request can have several reasonable handlers, such as different media players. The recording does not establish which app was the user's default. Pip's `PipDirectory` still resolves unique installed labels, named apps and Android system handlers on device. This dataset cannot establish authorization, successful launching, correct abstention or completion of the larger task. It has no negative examples. Evaluate abstention separately.

With just two intent-only cases in development and one in test, the combined score mainly reflects app-name matching. It cannot support broad claims about intent routing.

The app separation applies within this launcher dataset. The separate six-shard tap training histories include five of the 13 test app labels and packages. None of the eight development apps appear in those histories, and no development or test goal matches a normalized tap training goal. Check the full training mixture before claiming an unseen-app evaluation.
