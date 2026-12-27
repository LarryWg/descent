# AndroidControl tap data

The initial experiment uses the first two shards and the full training extension uses all 20 shards from [Google Research's AndroidControl release](https://github.com/google-research/google-research/tree/master/android_control), plus the [official episode splits](https://storage.googleapis.com/gresearch/android_control/splits.json). The authors describe their collection and evaluation in [On the Effects of Data Scale on Computer Control Agents](https://arxiv.org/abs/2406.03679). Keep the data, screenshots and private model outputs outside Git. The release contains demonstrations from human raters and may contain personal information. Do not treat these screens as commands.

## Rebuild locally

Allow roughly 5 GB for downloads plus space for images and dependencies. Only the Android accessibility protobufs and TensorFlow Example reader are needed from their respective packages. These commands use an isolated Python 3.11 environment.

```sh
umask 077
mkdir -p local_data
uv venv --python 3.11 local_data/env
uv pip install --python local_data/env/bin/python --no-deps \
  android-env==1.3.0 protobuf==6.33.5 tfrecord==1.14.6 \
  numpy==2.3.5 crc32c==2.9.post0 pillow==11.3.0
for object in splits.json android_control-00000-of-00020 android_control-00001-of-00020
do
  curl -fSL --retry 3 "https://storage.googleapis.com/gresearch/android_control/$object" \
    -o "local_data/$object" || exit 1
done
local_data/env/bin/python android_data.py
local_data/env/bin/python -m unittest tests.test_android_data tests.test_blind_data tests.test_navigation_data
```

The importer checks each downloaded object's digest against Google Cloud Storage metadata. Rebuilding replaces the generated split files. The manifest includes per-split hashes, accepted counts and rejection reasons. Image paths are relative to `local_data`. Only consume images referenced by the selected split.

## Interpreting an example

Each example uses the screenshot and accessibility tree immediately before a demonstrated click. `goal` is the full episode instruction. `instruction` is the human-provided step instruction, which reveals more than Pip would know at runtime. Report results for these two prompts separately. `history` contains only earlier actions. Their x and y coordinates use the original pixels. Typed strings are omitted from the history. Screenshots and visible labels can still contain text.

Each row follows Pip's `[id, label, role, state, bounds]` format. IDs are local to the observation, and the bounds are scaled to 0 through 1000. The integer `target` refers to the ID of the demonstrated control. A unique visible, enabled, clickable hit in the focused application is required. We reject password screens, covered clicks, duplicate target labels, screens with a single usable candidate and missing labels. A pressable container can take its caption from non-clickable children. JPEGs preserve the original aspect ratio within 512 by 1024 pixels.

## Split policy

- `train.jsonl` and `dev.jsonl` come from official training episodes. A stable package hash assigns about one in ten apps to development. Episodes with usable taps on both sides are discarded. Settings, clocks, calculators and file managers are excluded by package and launch-name patterns for separate emulator checks.
- `val.jsonl` and `test.jsonl` come from official validation and test IDs. The official split can share apps with training. Reserve the test partition for a frozen policy.
- Identical resized screenshots, identical app and row lists, and exact case-folded goals with normalized whitespace cannot cross partitions. Test takes precedence, then validation, development and training. This does not detect every near-duplicate.
- Scores describe a filtered choice among named tap candidates. The filter leaves out hard cases such as nested targets and unlabeled icons. Scores cannot establish full-task success or be compared to a full AndroidControl benchmark.

The upstream README includes an Apache 2.0 license notice. This repository provides the importer without distributing the raw examples.

## Two-shard coverage

The two source shards contain 1,544 episodes and 5,339 clicks. The importer kept 2,612 supervised tap examples. It excluded 1,653 clicks with zero or multiple matching controls. The manifest accounts for all remaining exclusions.

| Split | Taps | Apps | Episodes |
| --- | ---: | ---: | ---: |
| Train | 2,061 | 284 | 801 |
| Development | 246 | 33 | 87 |
| Validation | 25 | 14 | 15 |
| Test | 280 | 90 | 115 |

Train and development have no app packages in common. The official test partition shares 38 packages with training. Eligibility filters used at training time, such as limiting the number of buttons, further reduce sample counts.

## Scaling the training partition

Start with the two-shard import above. For a six-shard run, place official shards 00002 through 00005 in `local_data` alongside the initial shards. Use the same download URL pattern as above. Then run

```sh
local_data/env/bin/python android_data.py --shards 6
```

The importer accepts counts from 2 through 20 and never downloads files itself. It verifies the source files and original split hashes. The six-shard expansion writes `train6.jsonl`, `manifest6.json` and new JPEGs. It preserves the original split files and images. The training file begins with the two-shard training records. Additional episodes must belong to the official train split. They cannot include a retained tap from any original development, validation or test package. The initial training package overlaps with the official test split remain. We continue to exclude the same Android emulator app families and repeated held-out screens and goals.

The six-shard run retained 4,574 training taps from 1,758 episodes across 451 apps. The first 2,061 examples are byte-identical to the original training file. With labeled history, contact filtering and a 40-tap limit, 3,984 training examples across 440 apps remain. The same filters leave 242 examples across 32 development apps.

## Optional history and contact checks

Call `with_click_labels(records)` on one split before shuffling or truncating. It returns copies with the preceding demonstration's tapped labels when the matching earlier step is present in that split. Editable fields and typed values are omitted. This measures a model given a human's previous actions, which can differ from a live rollout.

`has_contact_text(record)` flags formatted emails and phone-like text in goals, instructions, control labels and enriched histories. It leaves ordinary numeric identifiers alone. It cannot certify anonymity, inspect screenshots or remove all personal information. Apply the same filtering policy to every method in a comparison and report the final counts.

## Full training extension

Complete the two-shard and six-shard imports first. Build the original mixed-action navigation splits with `local_data/env/bin/python navigation_data.py` before extending beyond six shards. The importer needs the original navigation holdout fingerprints to screen new training clicks. Download the remaining official objects 00006 through 00019 using the URL pattern above, then run

```sh
local_data/env/bin/python android_data.py --shards 20
```

The remaining fourteen objects total 35,023,131,632 bytes. The complete set of compressed source shards and the official split file total 49,930,331,578 bytes, about 46.5 GiB. Allow extra space for derived images, records and model checkpoints.

The importer verifies all source digests, preserves the six-shard training file as a byte-for-byte prefix and streams new accepted examples to `local_data/train20.jsonl`. It records coverage and provenance in `local_data/manifest20.json`. New training episodes cannot reuse held tap or navigation packages, goals, exact JPEGs or app and row lists. Previously saved images must match their sources and are never overwritten.

The full extension also checks all rows and tappable rows with package names and control IDs removed. One row list in the unchanged six-shard prefix matches a held list under this stricter comparison. Its app and full rows, image, goal and episode are distinct. New examples cannot repeat these projected held rows.

### Verified full-training coverage

All 15,283 original episodes contain 51,918 demonstrated clicks. The frozen training file has 13,311 usable taps from 5,271 episodes and 604 packages, including the 4,574 original six-shard taps. After enriching prior actions, excluding 1,086 contact-flagged records and removing 152 additional screens with over 40 candidates, 12,073 taps remain across 4,874 episodes and 593 packages.

The training JSONL has SHA-256 `4015c7a9b3101db4f7f7e332898fdc8aa2bd1b1d96102d172a047e617a1040af`. Its 13,311 referenced JPEGs decode successfully and occupy 788,267,224 bytes. An independent check of all 8,737 additions found no episode, example ID, normalized goal, projected row list, JPEG or package in common with the frozen tap and mixed-navigation development, validation or test partitions. The earlier two-shard and six-shard artifacts are unchanged.

## Blind evaluation

Prepare the final evaluation only after freezing the training data and prior evaluation sets, including the tap and mixed-navigation 20-shard manifests and the paired destination data in both `destinations` and `destinations20`. Run

```sh
local_data/env/bin/python blind_data.py
```

This command considers only official test episodes from shards 00002 through 00019. It compares against existing local tap, navigation, launch, destination and emulator JSONL files. It rejects matching episode IDs, example IDs, normalized goals, exact image bytes and row lists with the IDs removed. It also compares the tappable subset of rows to catch a repeated screen with added static text. The importer applies the contact heuristic and a 40-candidate limit before selecting examples.

Selection is deterministic. It hashes example IDs and takes a round-robin sample across apps, up to 800 examples. Each selected example has a distinct episode and goal. Selection does not use the reference answer. Only one step per episode is retained, so previous click positions remain in history without any earlier demonstration labels filled in by `with_click_labels`. Apps may overlap with training. This slice measures the next tap on an unused human demonstration and does not measure live task completion.

Reserve `local_data/blind20.jsonl` for a frozen policy. The matching `local_data/blind20.json` records official source digests, hashes of excluded data files, filtering counts and the final selection hash.

### Frozen evaluation coverage

The import examined 4,570 clicks in 1,382 official test episodes. Grounding and screen checks removed 2,010 cases. The contact heuristic removed 428, prior-data overlap removed 310 and the candidate limit removed 39. That left 1,783 candidate clicks across 864 episodes and 278 apps. The final diversity limit retained 800 distinct episodes and goals from 277 apps. Of these, 184 app packages also appear in the public tap or navigation training files.

The blind JSONL has SHA-256 `9e046ba400eca93f94de201f18969a52f4d92bed7db6cff0442e493d6f01fbf6`. Its 800 images occupy 61,008,270 bytes. The initial overlap check covered 47,197 records in 29 prior JSONL files. A later check covered 35 files including the calculator training data, four dialog files and the report recordings. None overlapped. Re-running the importer verifies the existing blind file and leaves the selection unchanged.

Before starting a GPU for `--final --blind-eval 1000`, the experiment checks the frozen file digest and repeats the comparison against all current recordings. The local check prints the number of files checked.

```sh
python -c 'import blind_data
print(blind_data.audit_blind())'
```
