# Descent compact controller

This experiment trains a local policy for Pip. It takes a user goal, app, recent actions and visible Android controls. It scores the available actions and Stop together. It cannot issue a command, authorize an action or verify an outcome. Keep those responsibilities in Pip.

[Chi McIsaac's Inkling](https://chimcisaac.co/writing/inkling) inspired the structured input, direct action scores and collection of labels from the student's own trajectories. Android offers less complete state than a game engine. An omitted control, a lost window or an ambiguous label can make a task impossible. A policy stop can mean success, uncertainty or refusal. The device must distinguish them.

The [main results](RESULTS.md), [tab experiments](TABS.md), [app and keypad experiments](ENTRY.md) and [cancellation checks](WAIT.md) separate recorded decisions from live outcomes. Every model here is experimental. The compact policy can propose taps after an explicit cancellation. Keep it out of automatic execution.

## Local checkpoints

The repository contains the source, tests and results. Training creates the checkpoints locally. Weights, device recordings and the optional AndroidWorld completion lab are excluded.

All paths below are relative to `runs/compact`. Extract each archive separately. The commands use the [three runtime packages](requirements-ort.txt) from the extracted archive. Each command reads one JSON request per line. None starts an Android client.

| Purpose | Archive | Command inside extracted directory |
| --- | --- | --- |
| General benchmark | `mirror/descent-compact-int8.zip` | `python -m compact.runtime .` |
| Retrained grouped entry | `entry-adapted/descent-entry-int8.zip` | `python -m compact.entry .` |
| Both original and grouped keypads | `layouts/descent-entry-int8.zip` | `python -m compact.entry .` |
| Separate tab destination study | `pointer/descent-tab-pointer-int8.zip` | `python -m compact.pointer .` |

A separate [11,484-parameter keypad experiment](DIGITS.md) takes two digit strings. Its archive `digit-study/descent-digits.zip` needs only NumPy. It has no language or Android interface.

The combined model is the local candidate for further keypad testing. The tab pointer is separate. No external veto classifier is bundled. The benchmark results do not include any post-hoc routing between these packages.

## Inputs and training

[MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) supplies one normalized 384-dimensional vector per distinct string. The controller adds features for role, state, geometry, literal matches, prior actions and the offered operation. Shared attention layers process the goal, history, read-only text and options. There is no next-token decoding, screenshot input or long-form answer generation. No target, step instruction, route, episode ID or verifier state enters the observation.

A tap-only menu returns an existing positive row ID. A mixed menu returns a zero-based option index. In both formats JSON null means Stop. The model can still choose an inappropriate action with high confidence. Its probabilities are uncalibrated.

The public demonstrations follow [the AndroidControl preparation procedure](../docs/DATA.md). The loader drops contacts, large menus, overlapping public screens and duplicate tap views for the initial fit. Additional runs explicitly reuse demonstrations under a second menu. Synthetic examples come from the existing [Android lab](../training_app/README.md), dialogs and controlled fixtures. Keep all source data, traces and checkpoints private.

## Reproduce locally

Run from the root of Descent after preparing the public and synthetic datasets. The commands use Python 3.11, the local Apple GPU when present, and two CPU threads for inference. The same training entry points accept `--device cpu` or `--device cuda`. Each run name is a new directory under `runs/compact`.

```sh
umask 077
uv venv --python 3.11 local_device/policy_env
source local_device/policy_env/bin/activate
uv pip install -r compact/requirements.txt
export TOKENIZERS_PARALLELISM=false
mkdir -p local_device/minilm-l6
rev=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
for asset in config.json model.safetensors tokenizer.json special_tokens_map.json tokenizer_config.json vocab.txt
do
  curl -fLsS "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$rev/$asset" -o "local_device/minilm-l6/$asset"
done
curl -fLsS https://www.apache.org/licenses/LICENSE-2.0.txt -o local_device/minilm-l6/LICENSE.txt
python -m unittest compact.test_policy
python -m compact.train first
python -m compact.train paired --augment --lr 0.0008 --width 120 --dropout 0.22 --layers 2 --epochs 9 --batch 128
python -m compact.train relation --augment --relational --mask-text 0.35 --width 144 --layers 3 --dropout 0.18 --epochs 10 --batch 128
python -m compact.tune joint-fixed --parent relation --epochs 2
python -m compact.combine blend first relation paired
```

The initial fit and combined heads reuse a fixed encoder. Joint tuning updates MiniLM and the controller. It disables encoder dropout and recomputes each text block with the gradient from the controller. The gradient test checks this against ordinary backpropagation. The head is selected by a development score weighting mixed choices at 40%, taps at 30% and six synthetic suites at 30%, with up to ten points deducted for proposing actions on stop cases.

## Live development

Use only the [disposable Android 15 emulator](../docs/DEVICE.md). Run one driver per device. No personal device, account or cloud inference service is needed.

```sh
python -m compact.live first development
python -m compact.live first teaching --split train --limit 24 --suites recovery search menus
python -m compact.train corrected --parent first --rollouts first/teaching --lr 0.00012 --epochs 4
python -m compact.train matched --parent first --rollouts first/teaching --lr 0.00012 --epochs 4 --replay-only
```

The student drives the app. A training-only reference labels each visited state, including detours, without changing the student's action. The control samples the same number of expert demonstrations per task. Both keep the same background records. The loader excludes exact held-out Lab and Search layouts, including row geometry. A task family or a subset of controls can still recur.

A route counts only if the app verifies the destination and the policy voluntarily stops. Recovery starts with one seeded wrong turn. The driver allows six choices on normal routes, seven on recovery, sixteen in search and eleven on the calculator. The device suite separately records arriving and stopping. The [Pip check](../docs/PIP.md) also records whether the client accepted a proposal, dispatched it and verified the resulting screen.

## Additional experiments

The datasets come from the existing [navigation](../docs/NAVIGATION.md), [device](../docs/DEVICE.md), [calculator](../docs/CALCULATOR.md) and [confirmation](../authority/README.md) experiments. For the form specialist, use the existing local study files under `runs/authority_runpod`. The name identifies the earlier study. Reading those JSON files here needs no cloud service. The private datasets and model files are excluded from Git.

```sh
python -m compact.train practice --practice --context --mask-text 0.35 --width 144 --layers 3 --dropout 0.18 --epochs 10 --batch 128
python -m compact.combine four practice first relation paired
python -m compact.tune context-pair --parent relation --conditioned --epochs 1 --batch 12 --lr 0.00018 --encoder-lr 0.000018
python -m compact.live four samples --split train --draws 3 --limit 16 --suites recovery search menus
python -m compact.reward reward --rollouts four/samples
python -m compact.train digits --keypad --width 96 --layers 2 --dropout 0.15 --mask-text 0.12 --batch 128 --epochs 18 --lr 0.001
python -m compact.combine field practice first relation paired --keypad digits
python -m compact.intent intent --parent field
python -m compact.intent pocket --parent intent --offset 4
python -m compact.train forms --forms --width 96 --layers 2 --dropout 0.15 --batch 128 --epochs 16 --lr 0.001
python -m compact.combine draft practice first relation paired --keypad digits --forms forms --pause pocket
python -m compact.combine grounded practice first relation paired --keypad digits --forms forms
python -m compact.intent timing --parent grounded --forms --epochs 12
python -m compact.intent relay --parent timing --offset 4
```

The reward experiment samples three attempts at each starting state. The return is one when the app confirms the result and the policy stops, zero otherwise. The policy update uses each attempt's deviation from the group mean with a clipped probability ratio. Uniform groups supply no update. The training teacher is used only for the supervised experiments.

The text encoder is shared across the four general heads. A keypad head scores layouts with ten digit keys and no multi-digit choices. The form head scores an edited, focused, single-field form with multiple buttons after text entry. Features describe whether the entered value appears in the request and which characters are next to it. Neither specialist is a verifier. A separate classifier reads only the user's request and can increase the probability of Stop. Its offset is subtracted from its logit. The model never receives an approval token.

The keypad head uses an equal-weight average of development accuracy on calculator decisions, single numbers and grouped quantities. Selection of the form head charges four times as much for a mistaken proposal as for an early stop, giving the regular dialog suite and the harder forms suite equal weight. The earlier confirmation study contributes synthetic training phrases and development cases. The original form audit stays out of training. An alternate name on the same form is a sensitivity check and is never counted as an independent task.

To compare devices, run these separately on an otherwise idle machine. The script warms up before measuring a fixed sample of 128 development decisions with a cold label cache and an immediate repeat. It then times the controller update on full batches of 96 synthetic **training** observations with inputs already prepared. These updates exist only in memory.

```sh
python -m compact.timing relation cpu
python -m compact.timing relation mps
```

## Second round of corrections

The search data uses training catalogs only. For a fixed page, reverse the order of two visits, or preserve the request and add a previous visit and return to history. The correct action can change from a tap to a scroll with the same controls. The sparse view retains only tappable controls from training menus and arrival examples, with a single-column layout. These views are synthetic.

```sh
python -m compact.train ordered --practice --context --order --mask-text 0.35 --width 144 --layers 3 --dropout 0.18 --epochs 10 --batch 128
python -m compact.combine route practice first relation paired ordered --keypad digits --forms forms --pause pocket
python -m compact.train fromstudent --parent practice --rollouts four/samples --order --sparse --batch 128 --lr 0.00014 --epochs 6
python -m compact.train fromexpert --parent practice --rollouts four/samples --order --sparse --batch 128 --lr 0.00014 --epochs 6 --replay-only
python -m compact.combine with-fromstudent practice first relation paired fromstudent --keypad digits --forms forms --pause pocket
python -m compact.combine with-fromexpert practice first relation paired fromexpert --keypad digits --forms forms --pause pocket
```

The portable graph uses dynamic quantization on the encoder and action heads. The export command needs both the main training packages and the runtime below. Run it once per new run directory. The Android probe uses the resulting graph and synthetic inputs. See [Android runtime](android/README.md) for the Kotlin build instructions.

```sh
uv pip install onnx==1.19.1 -r compact/requirements-ort.txt
python -m compact.portable draft
python -m compact.portable draft --fixture
python -m compact.portable draft --validate
python -m compact.live draft development --int8 --suites menus recovery search calculator device
python -m compact.live draft teaching --split train --int8 --suites search recovery menus --limit 48
```

```sh
python -m compact.train revisit --parent ordered --rollouts draft/teaching --order --sparse --batch 128 --lr 0.00012 --epochs 4
python -m compact.train revisit-control --parent ordered --rollouts draft/teaching --order --sparse --batch 128 --lr 0.00012 --epochs 4 --replay-only
python -m compact.combine with-revisit practice first relation paired revisit --keypad digits --forms forms --pause pocket
python -m compact.combine with-revisit-control practice first relation paired revisit-control --keypad digits --forms forms --pause pocket
python -m compact.combine focus relation ordered fromstudent revisit --keypad digits --forms forms --pause pocket
python -m compact.combine mirror relation ordered fromexpert revisit-control --keypad digits --forms forms --pause pocket
```

The last two policies have the same architecture, pause classifier, keypad head, form head and two common general heads. The two remaining general heads learn either from the student trajectories or from matched expert demonstrations. Both policies have the same number of parameters. The expert control resamples states within each task and may show a different fraction of stop cases. Each head chooses its own best development epoch.

## Select, freeze and evaluate

[Results and selection rationale](RESULTS.md) cover the matched controls, task outcomes, known failures and hardware. Generate both controller graphs before the final comparison. The float graph should reproduce the CPU model's greedy choices. Quantization can change a decision, so compare the INT8 graph separately on the live development tasks.

```sh
for name in focus mirror
do
  python -m compact.portable "$name"
  python -m compact.portable "$name" --fixture
  python -m compact.portable "$name" --validate
  python -m compact.live "$name" development --int8 --suites menus recovery search
done
```

Build and push the selected graph to DescentEval35 using [the Android instructions](android/README.md). Check the development stream before freezing. The freeze records the reasons for selection, source and weight hashes, runtime settings and independent copies of the model files. Each held evaluation writes to a fresh output directory. The benchmark compares the selected model with the original supervised baseline using exactly the same records.

```sh
name=mirror
python -m compact.evaluate freeze first --reason "Initial supervised baseline selected on development data"
python -m compact.evaluate freeze "$name" --reason "26/30 verified live development routes versus 25/30 for focus with nearly identical development scores"
python -m compact.evaluate held "$name" --int8
python -m compact.evaluate held "$name"
python -m compact.evaluate held first
python compare.py benchmarks/text-descent/start "runs/compact/$name/held-int8/start" --packages
python compare.py benchmarks/descent/start "runs/compact/$name/held-int8/start" --packages
python compare.py runs/compact/first/held/start "runs/compact/$name/held-int8/start"
python -m compact.replay "runs/compact/$name/held-int8/start" benchmarks/descent/start
python -m compact.replay "runs/compact/$name/held-int8/start" benchmarks/text-descent/start
python -m compact.live "$name" verified --split test --int8 --android --suites menus recovery search calculator device
```

The replay reads previously saved predictions. A compact action with score at least 0.95 replaces the reference proposal. Stops and all other actions retain the reference prediction. The replay checks matching IDs and targets. No large model is called, no request leaves the machine and no action is executed.

The optional Pip check requires both Freedive Control debug APKs, the instrumentation runner and only the control accessibility service enabled on the disposable emulator. It uses a temporary device loopback connection and the existing [Pip harness](../pip_smoke.py). Keep personal devices out of the experiment.

```sh
python -m compact.live "$name" pip --split test --int8 --android --suites pip
```

## Use the local model

Extract `runs/compact/mirror/descent-compact-int8.zip` in an empty directory. From there, use a Python 3.11 environment with the three pinned runtime dependencies. The model runs offline and processes newline-delimited JSON. The archive includes the graph, tokenizer, observation code, license and usage instructions. It contains no training traces or screenshots.

```sh
uv venv --python 3.11
uv pip install -r compact/requirements-ort.txt
echo '{"goal":"Open Trails","app":"Guide","history":[],"rows":[[8,"Trails","Button","tap"]]}' | .venv/bin/python -m compact.runtime .
```

The larger `descent-compact.zip` contains the full precision PyTorch model and accepts the same observations via `python -m compact.infer .`. Use its own `compact/requirements.txt`. Neither archive runs an app or performs an action.

Run the offline unit tests in the training environment after installing the ONNX packages. They use synthetic inputs and do not need a running emulator.

```sh
python -m unittest discover -s compact -t .
```

## Additional replay checks

The stricter [call selection study](RESULTS.md#stricter-rules-for-skipping-calls) uses the original locally saved image predictions and the archived development adapter referenced in [lineage](../benchmarks/lineage.json). Both are needed to verify the match. No external model is called.

```sh
python -m compact.selective calibrate
python -m compact.selective score
```
