# Stopping on a requested page

These paired examples teach a narrow decision. A person asks to open a specific page. When its title is already visible or its tab is selected, Pip should stop even though the screen still offers other actions.

## Build and load locally

Use the six AndroidControl source shards, approved tap training file and frozen two-shard tap and navigation partitions from [DATA.md](DATA.md) and [NAVIGATION.md](NAVIGATION.md).

```sh
umask 077
local_data/env/bin/python destinations.py
local_data/env/bin/python -m unittest -q tests.test_destinations
```

The default command writes only under `local_data/destinations/`. Load the paired training rows with the experiment's `--destinations` flag or the local loader.

```python
from experiment import load_rows

rows = load_rows("local_data/destinations", "train")
```

Each image path is relative to that directory. The loader shuffles rows. Group by `pair` and sort by `step` to reconstruct a transition. Never separate the two sides for evaluation. Keep all the data local. Contact and sensitive-field checks cannot detect every private detail, particularly in pixels.

## Six-shard results

The main file contains **38 pairs, 76 training rows** from 34 human episodes in 20 apps. There are 34 distinct destination names. A new static heading supported 34 pairs and a selected tab supported four. There are 12 additional tap requests on matching after screens from nine apps. The experiment loader accepted every row with and without images.

Of 3,912 candidate taps in eligible training packages, 636 were terminal, 2,349 failed the name or safety checks, 861 lacked the required screen evidence, three had too little visible change and 25 repeated an already accepted destination within the same app. Both builds produced identical file hashes. The source checksums, rejection counts and output hashes are in `manifest.json`.

An offline audit verified the labels, tap coordinates, images, matched pairs and held-out exclusions. The main set uses 73 distinct image paths. Three observations are shared by neighboring pairs. These examples are training material only. No held-out accuracy is implied by the acceptance count.

## Additional transitions from shards 6 through 19

Complete the [twenty-shard tap import](DATA.md) first. This command can run alongside the twenty-shard [navigation expansion](NAVIGATION.md) once the tap manifest is ready.

```sh
umask 077
local_data/env/bin/python -u destinations.py --shards 20
```

`local_data/destinations20/train.jsonl` contains **only additional pairs**. Select these with `experiment.py --destinations20`. Include `--destinations` as well to train on both sets. The matching optional next taps and the manifest are in `continue.jsonl` and `manifest.json` in that directory. Load each directory separately so image paths resolve correctly.

```python
from experiment import load_rows

original = load_rows("local_data/destinations", "train")
additional = load_rows("local_data/destinations20", "train")
```

The expansion preserves the six-shard files, checks their training hashes and excludes previously accepted app and destination combinations. It scans only the approved new training episodes and applies the same title, tab, action, image-change and safety checks. It additionally excludes matches to prior held-out control lists when package names and row IDs are removed, including the tappable subset. Freeze both destination directories before selecting the independent blind sample.

Out of 8,737 newly eligible taps, the importer retained **59 additional pairs** across 55 episodes and 34 apps. There are 48 matching headings, 11 selected-tab switches and 16 optional next-tap requests. The output uses 115 image paths. The loader accepted all 118 paired rows and 16 alternatives with and without images. The training file SHA-256 is `2922f9c099f776d3e1d365b90bd5108b82692c048f5df4659f3dfd73c3663d5d`.

| Source | Headings | Tab switches | Pairs | Balanced rows | Optional alternatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original six shards | 34 | 4 | 38 | 76 | 12 |
| Added fourteen shards | 48 | 11 | 59 | 118 | 16 |
| Combined | 82 | 15 | 97 | 194 | 28 |

Together, the two training files span 50 apps, 89 episodes and 89 distinct names. Each app and destination combination appears once. The audit found no overlap between added and earlier episodes or app and destination combinations, and no matches to the frozen evaluation goals, images or controls.

## What the examples mean

- `train.jsonl` contains one row before the recorded tap and one immediately after it. Both carry the same generated goal, such as “Open Sports.” The before target is a positive current control ID. The after target is null. Both have empty histories so the screen must support the decision without a record of what was just tapped.
- `continue.jsonl` contains optional alternatives for some after screens. Each repeats the same image and rows as a stop example but asks for the immediately following safe, grounded tap. Join on `pair`. These examples verify the next control only. Loading them in addition to the main file changes the class balance.
- Use the current app, goal, image and rows as policy input. Keep IDs, step, pair, evidence and targets for bookkeeping. The instruction repeats the goal. Up to 12 ordinary static text rows are included in screen order, independently of the target. They have no tap action. The model sees no annotation identifying a heading.

## Acceptance checks

The importer verifies hashes for the selected shards, the split file, the approved tap data and the frozen navigation partitions. It uses only approved official training episodes. It excludes reserved packages and packages from the original development, validation and test sets. Both observations are checked for matching held-out JPEGs, control rows and normalized goals. It also rejects repeated destinations within an app.

The source tap must land unambiguously on a short, visible, non-sensitive control. The importer replays the recorded coordinates against the original accessibility tree offline and checks the encoded before image against the frozen tap JPEG. It requires an immediately following screen in the same focused app and another demonstration action after that screen. Final actions are excluded. The center of the screen must visibly change. At least 2% of pixels in the middle 60% of a 64 by 100 grayscale image must change by 16 levels or more.

The next screen must retain at least two tap choices and show the complete tapped name exactly once, ignoring case and repeated whitespace. At least one other unselected control must remain. A match explained entirely by app or package words is excluded. Either of the following supports stopping.

- A new static title appears in the top fifth of the screen, outside tappable or scrollable containers. It has a title resource ID, sits in an app bar or aligns with a back control. Merely finding the name in body text is insufficient.
- A prior unselected control becomes selected at the same position in the top or bottom quarter. A neighboring selected control in the same row must become unselected and remain in place.

AndroidControl has no explicit heading attribute here. The structural tests are conservative approximations. These pairs ground generated page-opening requests in observed transitions. They do not establish completion of the demonstrator's original task, persistence of the page or reliable stopping on other apps.
