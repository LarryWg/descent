# Getting to the right tab and stopping

The frozen [general controller](RESULTS.md) stopped without a tap on both Android Clock requests in the Pip harness. It also correctly left the two no-tap cases alone. These four requests informed the next experiments. They remain regression checks. The synthetic test cases below use separate goals, layouts and phrasing. Several decisions share each layout.

## What changed

Android exposed a tappable row and an uppercase caption at nearly the same location. The Clock app also shared its name with one of its own tabs. The experiments isolated each of these effects before trying a different way to represent the goal. No screenshots entered any model.

1. [Collapse nested captions](rows.py) only when an inactive TextView is inside one enabled tappable parent with an identical label. Preserve selected, disabled, ambiguous and unrelated rows. The underlying model stays the same.
2. [Train matched policies](tabs.py) on identical requests and choices with different screen representations. Both saw 10,240 decisions, including 6,144 stops, for ten epochs from the same initialization. The mixed condition included nested labels in half the layouts. A frozen MiniLM encoder supplies features to a 309,793-parameter head. Development accuracy was 480/480 for the mixed model and 416/480 for the flat model.
3. [Change the app name](tab_names.py) while keeping every control, action history and answer fixed. Start from the same mixed checkpoint. Each continuation used 12,800 decisions and six epochs. Both include a distinct app title in one copy of every layout. In the second copy one policy saw another distinct title and the other saw a title that matched a tab.
4. [Point to a word in the request](pointer.py) with a 37,825-parameter head over the same frozen encoder. It saw 6,400 synthetic instructions and learned the first destination token or a stop token. The lowest loss on 640 development requests occurred at epoch one of twelve. A unique, enabled, unselected tap target can collect probability from matching words in the goal. Unclaimed and disputed tokens contribute to Stop. The model can still mistake the app name for the destination.

All three fits used the Apple GPU. We saved split hashes before training. The first two comparisons select by development error with a wrong proposal costing four times an early stop. The pointer uses development cross entropy. INT8 scores below were collected after selection. Each study has a different test set.

## Nested captions

The 72 reserved layouts each give four requests to act and six to stop. A false proposal means acting on a stop case. A wrong tap means acting on the wrong control when a tap was appropriate.

| Model | Correct out of 720 | Early stops | Wrong taps | False proposals out of 432 |
| --- | ---: | ---: | ---: | ---: |
| General | 449 | 163 | 6 | 102 |
| General with nested captions collapsed | 562 | 36 | 6 | 116 |
| Flat training | 617 | 83 | 0 | 20 |
| Mixed training | 703 | 14 | 0 | 3 |

Collapsing captions recovered many missed taps but increased unwanted proposals. Mixed training did much better on these invented screens and still failed to act in both Pip navigation cases.

## Shared names

The 60 reserved layouts each have ten requests. Every request is scored twice with a different app title. Each column contains 240 cases that need a tap and 360 that need a stop.

| Model | Distinct title correct | Shared title correct | False proposals with shared title | Wrong taps with shared title |
| --- | ---: | ---: | ---: | ---: |
| Mixed training | 567/600 | 425/600 | 57 | 47 |
| Continued with distinct titles | 578/600 | 424/600 | 124 | 32 |
| Continued with shared titles | 559/600 | 497/600 | 57 | 21 |

Learning about shared names recovered 73 decisions with a shared title and lost 19 with a distinct title compared with the matched continuation. The shared-title run had the better development objective, 85.76 versus 82.71.

## Pointing to a destination

The final test uses 72 further layouts. It changes phrasing and labels, includes nested captions, adds unrelated digit buttons and varies whether the active tab is also tappable.

| Model | Correct out of 720 | Early stops | Wrong taps | False proposals out of 432 |
| --- | ---: | ---: | ---: | ---: |
| General | 412 | 223 | 6 | 79 |
| Shared titles | 523 | 155 | 3 | 39 |
| Destination pointer | 532 | 136 | 13 | 39 |

The pointer gained nine correct decisions but proposed ten more incorrect actions. It proposed a tap on 20/72 requests to check first, compared with 9/72 for the shared-title model. A higher aggregate score is insufficient reason to use it for execution.

## Pip regression

Pip ran with its own accessibility service and instrumentation on the disposable Android 15 emulator. The host prepared structured inputs. The Android graph chose each action. Success requires both Pip's verified completion and an independent check of the selected tab. For refusals, the app must stay put. Both navigation goals concern showing a tab. Neither asks to start a stopwatch or enter a timer value.

| Model | Reached requested tab | Reached and verified by Pip | Correct no-tap requests |
| --- | ---: | ---: | ---: |
| General | 0/2 | 0/2 | 2/2 |
| General with nested captions collapsed | 2/2 | 1/2 | 2/2 |
| Mixed training | 0/2 | 0/2 | 2/2 |
| Shared titles | 2/2 | 1/2 | 2/2 |
| Destination pointer | 2/2 | 2/2 | 2/2 |

Collapsing captions completed Timer and proposed another tap after reaching Stopwatch. The shared-title model completed Stopwatch and proposed another tap after reaching Timer. Pip withheld completion in both cases. The results do not justify picking a different policy for each request.

The pointer proposed the requested control, then stopped on the new screen in both navigation cases. Pip and the independent app check verified both destinations. The pointer also declined to act on the open question and the absent tab. All six Android predictions agreed with the Mac, with zero image bytes sent. This is the first version here to pass all four checks. The four requests were known before training. Unwanted taps on the separate synthetic test still rule out treating the pointer as a reliable indicator of permission.

## Reproduce

Use the [training environment](README.md) and the frozen general model. Work in a clean run directory. Commands create new files and fail if a prior selection or its results would be overwritten.

```sh
python -m compact.tab_eval lock
for kind in flat mixed
do
  name="tabs-$kind"
  python -m compact.train "$name" --tabs "$kind" --width 96 --layers 2 --dropout 0.16 --mask-text 0.15 --batch 128 --epochs 10 --lr 0.001
  python -m compact.portable "$name"
  python -m compact.portable "$name" --validate
done
python -m compact.tab_eval freeze
python -m compact.tab_eval score
python -m compact.name_lock
for kind in shared different
do
  python -m compact.tab_names "$kind"
  python -m compact.portable "$kind-names"
done
python -m compact.name_eval freeze
python -m compact.name_eval score
python -m compact.role_train pointer
python -m compact.role_export export
python -m compact.role_export freeze
python -m compact.role_export score
```

One list in the app name training source was reformatted after the experiment. The archived source at `runs/compact/name-source/compact/tab_names.py` matches the recorded hash. We checked that the two syntax trees agree. The original hash check still requires the archived copy when replaying that run. New runs lock the current source.

The optional regressions require the [Android runner](android/README.md) and the two Pip debug APKs. Push the matching graph before each command. Use `python -m compact.tab_eval pip-rows` with mirror, `python -m compact.tab_eval pip` with tabs-mixed, `python -m compact.name_eval pip` with shared-names and `python -m compact.role_export pip` with pointer. The pointer archive needs `python -m compact.pointer .` because its inputs differ from the general model.
