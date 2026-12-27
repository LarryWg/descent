# Offline Android navigation

Build a mixed action dataset from the public [AndroidControl](https://github.com/google-research/google-research/tree/master/android_control) release with the same environment and frozen tap files as [DATA.md](DATA.md). The importer runs locally. It verifies each source shard, the Google split and the checksums of the four original tap files. Start with the two-shard dataset once.

```sh
umask 077
local_data/env/bin/python navigation_data.py
local_data/env/bin/python -m unittest tests.test_navigation_data
```

The outputs are `train.jsonl`, `dev.jsonl`, `test.jsonl`, the split hashes and counts in `manifest.json`, and JPEGs under `images/`. Resolve each record's image relative to `local_data/nav/`. Load only referenced images. Keep private data local. The importer rejects password screens and formatted contact text but cannot guarantee anonymity or detect private details in pixels.

## Expansion to six shards

Once the first six shards, `local_data/train6.jsonl` and `local_data/manifest6.json` are in place, run the expansion separately.

```sh
umask 077
local_data/env/bin/python navigation_data.py --shards 6
```

This writes `local_data/nav/train6.jsonl`, `local_data/nav/manifest6.json` and images for the added episodes. The original navigation training file remains a byte-for-byte prefix of the expansion. Use the expanded training file alone to avoid double counting. The command leaves the original navigation files and their images untouched. It reads new observations only from shards 2 through 5, after checking the original manifests and all six shard hashes.

Every added episode must be in both Google's training partition and the added tap records. A new episode cannot reuse an original episode ID. Every added screen must belong to an eligible tap package from its episode. The importer rejects reserved packages and packages present in the original tap development, validation or test partitions. It also checks the resized JPEG, app plus row list, and whitespace-normalized, case-insensitive goal against the original tap and navigation holdouts. These exact checks cannot detect every near-duplicate.

## Expansion from six to twenty shards

Complete the [twenty-shard tap import](DATA.md) first. The navigation expansion reads the verified local shards, `local_data/train20.jsonl`, `local_data/manifest20.json`, both prior tap and navigation training files and their frozen holdouts. It makes no network requests.

```sh
umask 077
local_data/env/bin/python -u navigation_data.py --shards 20
local_data/env/bin/python -m unittest -q tests.test_navigation_data tests.test_android_data tests.test_blind_data
```

The outputs are `local_data/nav/train20.jsonl`, `local_data/nav/manifest20.json` and images referenced by the new rows. Use the expanded file alone. Its first 5,437 rows are the exact bytes of `local_data/nav/train6.jsonl`. The importer verifies prior hashes and prefixes, scans only shard numbers 6 through 19 for new demonstrations, and refuses a conflicting image instead of overwriting it. Only episodes added by the approved tap expansion can contribute rows. The split files and image paths for development and test remain unchanged.

The twenty-shard manifest reports added counts by action, distinct packages and episodes by action, scroll directions and the number of screens offering a text candidate. The same current-screen and literal-text rules apply to every shard. There is no resampling of rare actions.

In `experiment.py`, `--nav-split train20` selects this combined file. Adding `--fresh20` limits the sample to episodes outside the six-shard set, spreads the sample across apps and reserves about half of a mixed-action batch for non-click demonstrations when available. This changes the sampled action mix without modifying the dataset.

The added rows also use the blind evaluation importer's stricter control comparison. It drops row IDs, ignores the package and checks both all rows and the tappable subset. In the frozen six-shard prefix, 25 of 5,437 examples share such a control list with a prior holdout. Twenty-two have just one tappable control and two have the same package as a match. The earlier app-plus-complete-row, image, episode and goal checks found no overlaps. Preserving the prefix retains these 25 examples. `prefix_projection_matches` records their count separately.

Freeze both twenty-shard training files before constructing `blind20.jsonl`. Its importer excludes all training episodes, normalized goals, images and control lists from the new evaluation sample. The navigation importer never reads the blind test file.

### Inconsistent screenshot dimensions

For otherwise eligible non-click frames, the importer compares the image dimensions with the declared width and height. It skips only a size mismatch, identifies the episode and step in the log, and increments `mismatched_screenshot_dimensions`. This avoids grounding a landscape image with portrait coordinates. Earlier and later actions retain their original step indices and histories. Other decoding failures remain errors.

On shard 16, training episode 10261 contains a wait at zero-based step 3. Its PNG and active window measure 2400 by 1080, while the recorded dimensions say 1080 by 2400. Both neighboring screens are portrait. A second mismatch in shard 17, episode 8519 at step 8, is a terminal observation with no action to import.

## Reading a record

The model may see the app, original goal, history, current rows, screenshot and available actions. Each row has a current positive ID, visible label, role, action/state string and bounds normalized to 0 through 1000. Each action uses Pip's tool JSON. `target` is a **zero-based index** into `actions`. A control referenced inside a proposal uses its actual positive row ID.

```python
from navigation_data import available

choices = available(record["rows"], record["goal"])
assert choices == record["actions"]
demonstrated = choices[record["target"]]
```

Use `kind`, `target`, record ID, episode and step only for bookkeeping and scoring. The per-step `instruction` often specifies the expected action. Using it as a prompt measures a different task from choosing the next action for a goal. Never derive the candidates from it. History contains earlier operations without typed strings.

The optional `experiment.py --nav-history` comparison adds the visible labels of earlier demonstrated taps from the same mixed-action split and episode. Unknown targets and text fields stay unlabeled. The lookup excludes current and future decisions. This is teacher-forced history. In live execution, Pip sees only the actions it actually took, which can lead to different screens. Report the two settings separately.

## Candidate rules

Every screen gets the same back and wait options plus what the visible controls and goal support. The original named click rows keep their IDs. Native panes and text fields can add rows. A screen with more than 51 proposals is dropped whole. This leaves room for a separate abstention choice in a 52-letter policy.

| Kind | Example proposal | How it is matched |
| --- | --- | --- |
| click | `{"tool":"do","mode":"act","tap":3}` | The frozen, unambiguous baseline target must still be tappable. Editors are not tap options. |
| scroll | `{"tool":"do","mode":"act","scroll":"down","ref":9}` | Prefer the native directional or page operation. If Android only exposes generic item order, map down to forward and up to backward. Reject zero or multiple matching panes. |
| navigate_back | `{"tool":"do","mode":"act","key":"back"}` | Device navigation back. |
| wait | `{"tool":"look","wait":true}` | Ask for a new view after waiting. |
| input_text | `{"tool":"do","mode":"act","type":"apples","ref":4}` | Require one visible, enabled, empty, focused search field with Android's set-text action. Only short quoted or query phrases extracted verbatim from the goal are offered. The submitted text must match exactly, including case. |

Native actions follow Freedive's `PipProtocol.kt`, `ControlTree.scrollActions`, `PipBinding.kt` and `PipObservation.kt`. Generic scroll order is an approximation when the UI does not expose its axis. The data tests supervised choice among candidate actions. It does not demonstrate execution, successful text submission or independent task completion. A device runtime must still check fresh targets and authorization.

## Splits and coverage

Each added state must use a package already seen in an eligible tap from the same episode. Frozen training episodes are the only source of new training rows. The settings, clock, calculator and files exclusions from the tap importer still apply. Development stays on its original app split. Official validation is omitted entirely and official test is reserved for a frozen evaluation. The importer rejects exact image and matching row fingerprints from other original splits, then deduplicates images, rows and normalized goals across the new splits.

| Partition | Click | Scroll | Back | Wait | Type | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original training | 1,624 | 274 | 165 | 241 | 9 | 2,313 |
| Added shards 2-5 | 2,231 | 380 | 168 | 337 | 8 | 3,124 |
| Six-shard training | 3,855 | 654 | 333 | 578 | 17 | 5,437 |
| Added shards 6-19 | 7,755 | 1,032 | 676 | 1,202 | 27 | 10,692 |
| Twenty-shard training | 11,610 | 1,686 | 1,009 | 1,780 | 44 | 16,129 |
| Development | 237 | 17 | 27 | 39 | 2 | 322 |

The six-shard file contains 1,580 training episodes and 439 packages. Its SHA-256 is `e1086666898d00f14d0cb80ec36badde0e162e84c4fade30f226ddc2902c1071`. All 5,437 examples pass the original app-plus-rows, image, goal and episode checks. The stricter package-independent comparison finds the 25 historical matches described above.

The twenty-shard file contains 4,883 training episodes and 591 packages. Its SHA-256 is `1443d1d5b5caabe160819dffb535033db15b2560c7aa03e6282ff9f38f680c9c`. The expansion dropped 30 control-list matches and one incorrectly sized image. An offline audit reconstructed every candidate list, checked each tap ID against its original label, decoded every JPEG and found no held-out matches among the 10,692 added examples.

| Action in twenty-shard training | Packages | Episodes |
| --- | ---: | ---: |
| Click | 587 | 4,795 |
| Scroll | 274 | 782 |
| Back | 238 | 705 |
| Wait | 396 | 1,398 |
| Type | 39 | 44 |

Scroll targets include 921 down, 560 forward, 77 backward, 56 up, 62 right and 10 left. A text candidate appears on 12 original training screens, 23 in the six-shard file and 67 in the twenty-shard file. The 44 text demonstrations cover a narrow set of searches. Report per-action accuracy and support alongside aggregate results.

The held-out file has 282 examples. No model was evaluated on it to prepare these counts.

## Optional paired stopping examples

Run this command separately after building the six-shard tap split. It writes `local_data/endpoints6.jsonl`, new final JPEGs in `local_data/nav/images/` and counts in `local_data/nav/endpoints6.json`. It leaves all navigation splits untouched.

```sh
umask 077
local_data/env/bin/python navigation_data.py --shards 6 --endpoints
```

This optional file uses the original tap schema. Each pair has a pre-action state with a positive tap ID followed by the actual next and final observation with `target=null`. The two records have the same goal and app. Both use that goal in the instruction field. The pre-action state already exists in the six-shard tap data. Including both files increases its training weight. Never split a pair across partitions or use this training file for evaluation.

From 1,503 eligible training episodes, 867 lacked an eligible final click, 511 failed the goal filter and 116 lacked a qualifying destination. The remaining nine pairs span eight apps. The file contains 18 records and has SHA-256 `f90d7f24fb16b9c02de98e67266a50c855593b93235fd11acd988ead6cfe8b90`.

Each pair must have a grounded last click, matching app, changed tap rows and changed image, valid aligned screen and tree counts and between two and 40 tap candidates on both screens. Both states are checked against frozen tap and navigation fingerprints. The filters exclude known held-out packages, sensitive or modifying goals, obvious contacts, password fields, occupied or focused editors, open keyboards, progress bars and common failure, purchase or confirmation labels.

The evidence is a newly selected item in one pair or a newly visible short static label in the top quarter of the screen in eight pairs. Each label shares a non-generic term of at least four letters with the goal and tapped label, or at least two such terms with the goal. A top-of-screen label can be something other than a heading. AndroidControl records the end of a human trace without a separate success judgment. These are weak signals for when to stop. They do not prove that the requested task succeeded.

A second pass over the raw trees found that **three of the nine matches relied entirely on words from the package or previously opened app name**. In six pairs, at least one matching word remained after excluding those names. In four pairs, a remaining word also appeared in the tapped label. The file was kept fixed for the experiment already using it. Any stronger filter should use a separately versioned dataset.

Use the images when possible because a static heading may be absent from the clickable rows. Disable automatic click labeling when loading only these pairs. That helper can recover a prior label for the final screen alone, creating a shortcut. The original history still includes the final click on the final screen.

```python
from experiment import load_rows

pairs = load_rows("local_data", "endpoints6", labeled_history=False, vision=True)
```

The loader shuffles records. Match records by episode ID and order by step if preserving a pair is required. The local loader admitted all 18 records with or without click labeling. This small, heavily filtered sample cannot establish a general stopping policy.
