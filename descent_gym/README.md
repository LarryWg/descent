# Descent Gym

**Can a compact policy recover after a bad tap and still tell when to stop?** Train on generated phone tasks, then compare the policy with a matched replay control on fresh layouts, in MobileGym and on Android.

Read the [experiment report](RESULTS.md), [model card](MODEL_CARD.md), [original protocol](PROTOCOL.md) and [follow-up decisions](FOLLOWUP.md). The two [INT8 releases](https://github.com/LarryWg/descent/releases/tag/descent-gym-v0.1.0) are proposal-only research models. Neither qualifies for production use.

## Try a model

Download one archive and verify it against `SHA256SUMS` in the release. Extract each model into its own empty folder. The Python programs below run from inside that folder. They need no account or emulator. The installer needs access to packages once.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m descent_gym.replay . --count 16
.venv/bin/python -m descent_gym.replay . --count 4096
.venv/bin/python -m descent_gym.paired . paired.json
.venv/bin/python -m descent_gym.clock_transfer . timers.json
```

On the 4,096-goal replay, Recovery records 4,012 passes and Balanced records 3,504. The paired test has separate counts for getting the task right, leaving the phone alone when asked and doing both for the same initial state. See [benchmarks.json](benchmarks.json) for counts and digests. Report paths must be new.

To follow one episode step by step, use an invented task. The session sees only the first request and the observations. Only the simulation runs the action.

```python
from descent_gym.runtime import Policy
from descent_gym.tasks import make_task
from descent_gym.world import Phone

policy = Policy(".")
env = Phone(make_task("test", 0, active=True))
session = policy.start(env.observe().goal)
while not env.done:
    frame = env.observe()
    index, probability, stop_probability = session.evaluate(frame)
    action = frame.choices[index]
    print(frame.screen.app, frame.screen.pane, action)
    env.step(action)
session.close()
print("Verified", env.passed(), env.defect)
```

`Policy.start` never grants approval. A changed instruction or invalid observation ends the current session. Use the complete graph or the bound session API. Calling the action-only graph by itself omits the request filter. A tap from the policy must never override a guard.

## Reproduce training

Run all remaining commands at the root of the research checkout. To get the exact release, run `git clone --branch descent-gym-v0.1.0 https://github.com/LarryWg/descent.git` and then `cd descent`. Keep training artifacts under the ignored `runs` and `local_device` directories. Start with new output folders. The controller needs no pretrained network, external dataset, Android SDK or cloud service. The language and export steps need the pinned public model.

```sh
set -eu
umask 077
uv venv --python 3.11 local_device/gym-env
. local_device/gym-env/bin/activate
uv pip install -r compact/requirements.txt -r compact/requirements-ort.txt onnx==1.19.1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
G=runs/gym-reproduction
mkdir -p "$G"
python -m unittest discover -s descent_gym -t .
python -m descent_gym.study pilot "$G/pilot"
```

The pilot is a one-seed check of the workflow. It intentionally refuses to score reserved tasks. The full experiment uses five seeds, 768 starting episodes and three rounds of 1,024 tasks. The original control study ran on an A40 with Python 3.12.3 and PyTorch 2.8.0+cu128. Use `device=cuda` on a prepared CUDA machine or keep `cpu` to reproduce locally. The Apple GPU is supported for the later text experiments through `--device mps`. Versions, precision, thread scheduling and hardware can affect optima.

```sh
device=cpu
python -m descent_gym.study study "$G/control" --device "$device"
python -m descent_gym.bench "$G/control" --device "$device"
rev=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
base=local_device/minilm-l6
mkdir -p "$base"
for name in config.json model.safetensors tokenizer.json special_tokens_map.json tokenizer_config.json vocab.txt
do
  if ! test -f "$base/$name"
  then
    curl -fsSL "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$rev/$name" -o "$base/$name"
  fi
done
if ! test -f "$base/LICENSE.txt"
then
  curl -fsSL https://www.apache.org/licenses/LICENSE-2.0.txt -o "$base/LICENSE.txt"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for mode in frozen tokens tune
do
  python -m descent_gym.intent "$mode" "$G/language/base-$mode" --device "$device"
done
for mode in tokens tune
do
  for seed in 2563 977 411
  do
    python -m descent_gym.intent "$mode" "$G/language/order-$mode-$seed" --contrast --seed "$seed" --device "$device"
  done
done
python -m descent_gym.select "$G"
language=$(python -c 'import json,sys
print(json.load(open(sys.argv[1]))["language"])' "$G/choice.json")
parent=$(python -c 'import json,sys
print(json.load(open(sys.argv[1]))["control"])' "$G/choice.json")
python -m descent_gym.study score "$G/control"
for variant_dir in "$G"/language/*
do
  if test -d "$variant_dir"
  then
    python -m descent_gym.intent score "$variant_dir"
  fi
done
python -m descent_gym.export "$G/control" "$G/language/$language" "$G/initial"
python -m descent_gym.evaluate "$G" "$G/initial" "$G/first-results"
```

The study records source hashes, training seeds, example counts and the development winner before scoring. Selection picked `37-correction.npz` and `order-tune-411` in the A40 run. `intent.py` checks the base weights against a pinned SHA-256. The control and learned veto were trained separately. No phone data needs to leave the workstation.

### Recovery and release variants

The recovery study adds misregistered digits, nearby tabs and misleading names. It compares the same number of learner and expert labels per task. The first export below corresponds to Recovery. Balanced keeps that action scorer and fits a different text filter. The text studies after the A40 run used local MPS. Change `text_device` to `mps` for Apple Silicon or `cuda` for a CUDA machine.

```sh
text_device=cpu
python -m descent_gym.recovery fit "$G/repair" --parent "$G/control/$parent"
python -m descent_gym.recovery score "$G/repair"
actor=$(python -c 'import json,sys
print(json.load(open(sys.argv[1]))["winner"])' "$G/repair/selection.json")
python -m descent_gym.memory_check "$G/repair/$actor" "$G/memory.json"
python -m descent_gym.export "$G/repair" "$G/language/$language" "$G/recovery" --repaired
python -m descent_gym.expanded "$G/expanded" --device "$text_device"
python -m descent_gym.export "$G/repair" "$G/expanded" "$G/full" --repaired --expanded
python -m descent_gym.mining "$G/expanded" "$G/mining" --device "$text_device"
for candidate in random mined
do
  python -m descent_gym.export "$G/repair" "$G/mining/$candidate" "$G/$candidate" --repaired --mined
done
python -m descent_gym.balance "$G/expanded" "$G/balance" --device "$text_device"
python -m descent_gym.export "$G/repair" "$G/balance" "$G/balanced" --repaired --balanced
python -m descent_gym.activity_study "$G/activity"
for model in recovery full random mined balanced
do
  python -m descent_gym.replay "$G/$model" > "$G/$model-replay.json"
  python -m descent_gym.paired "$G/$model" "$G/$model-pairs.json"
  python -m descent_gym.challenge "$G/$model" "$G/$model-challenge.json"
  python -m descent_gym.clock_transfer "$G/$model" "$G/$model-clock.json"
done
python -m descent_gym.comparison "$G/recovery-pairs.json" "$G/balanced-pairs.json"
python -m descent_gym.efficiency "$G/recovery" "$G/speed.json"
```

`comparison` expects two reports from the same test. It resamples families as a unit. `challenge` includes a Python replay of the published Clock prompts and independent checks of 24 other wording pairs. `clock_transfer` has 64 further pairs. `efficiency` measures host inference only. The [bundle builder](bundle.py) accepts the specific release lineage. It deliberately excludes the experimental graph containing earlier general navigation weights.

### Alternative classifiers

```sh
python -m descent_gym.readout "$G/readout" --device "$text_device"
python -m descent_gym.adapt "$G/dialogue" --device "$text_device"
python -m descent_gym.last_layer "$G/last" --device "$text_device"
python -m descent_gym.export "$G/repair" "$G/readout" "$G/frozen" --repaired --shared
python -m descent_gym.export "$G/repair" "$G/dialogue" "$G/adapted" --repaired --dialogue
python -m descent_gym.export "$G/repair" "$G/last" "$G/layer" --repaired --last-layer
python -m descent_gym.calibrate "$G/calibration.json" "$G/recovery" "$G/frozen" "$G/adapted" "$G/layer"
```

The availability experiment selected the dialogue readout at 0.99. Use `--threshold 0.99` with `--dialogue` for that particular operating point. Do not interpret a threshold as permission.

### Smaller request filters

For a CPU-only comparison of word and phrase classifiers, run the following in the research checkout. The training command needs PyTorch but no pretrained weights. The scoring command also works with the two extracted archives as the last two arguments. It uses only their common action branch for the small models.

```sh
python -m descent_gym.linear train "$G/linear"
python -m descent_gym.linear score "$G/linear" "$G/recovery" "$G/balanced"
```

The result includes the [word order and informal language study](order_check.py). To run just those 384 pairs for an extracted archive, use `python -m descent_gym.order_check "$G/recovery" "$G/order.json"`. This is a simulation.

### Learning word order

The three training branches start from the same Balanced checkpoint. Run all three before scoring the reserved order examples. These commands also replay the earlier diagnostics. The unmodified Balanced model uses its original threshold. The control can select the starting checkpoint at a recalibrated threshold.

```sh
python -m descent_gym.ordering "$G/balance" "$G/ordering" --device "$text_device"
for method in ordinary reversed ranked
do
  python -m descent_gym.export "$G/repair" "$G/ordering/$method" "$G/syntax-$method" --repaired --ordered
done
for model in recovery balanced syntax-ordinary syntax-reversed syntax-ranked
do
  python -m descent_gym.order_transfer "$G/$model" "$G/transfer-order-$model.json"
done
for model in syntax-ordinary syntax-reversed syntax-ranked
do
  python -m descent_gym.order_check "$G/$model" "$G/order-$model.json"
  python -m descent_gym.paired "$G/$model" "$G/pair-$model.json"
  python -m descent_gym.challenge "$G/$model" "$G/challenge-$model.json"
  python -m descent_gym.clock_transfer "$G/$model" "$G/clock-$model.json"
  python -m descent_gym.replay "$G/$model" > "$G/replay-$model.json"
done
```

## MobileGym

The [fork](https://github.com/LarryWg/mobilegym) uses [this upstream revision](https://github.com/Purewhiter/mobilegym/tree/5fbd3f34be0e9780ae4b1e9d5089963ddbd05d38). App components, selectors and visibility rules are version-sensitive. Build the browser simulator in a fresh folder. These commands assume the training environment above and also work with extracted release directories substituted for `$G/recovery` and `$G/activity`.

```sh
git clone https://github.com/LarryWg/mobilegym.git local_device/mobilegym
git -C local_device/mobilegym checkout --detach 5fbd3f34be0e9780ae4b1e9d5089963ddbd05d38
(
  cd local_device/mobilegym
  npm ci --ignore-scripts --no-audit --no-fund
  ./node_modules/.bin/vite build
)
uv pip install playwright==1.66.1
python -m playwright install chromium
python -m descent_gym.mobilegym reserved "$G/calculator.jsonl" --model "$G/recovery"
python -m descent_gym.transfer "$G/recovery" reserved "$G/drafts.jsonl"
python -m descent_gym.stopwatch "$G/activity" "$G/stopwatch.jsonl"
# After the word order study, try paired requests on fresh draft fixtures.
python -m descent_gym.draft_order "$G/order-drafts.jsonl" "$G/recovery" "$G/balanced" "$G/syntax-reversed"
```

The driver fulfills requests from the local build and blocks other origins. An OS shortcut opens an app. The policy receives visible structured controls. The evaluator seeds synthetic records and checks the final message store independently. The stopwatch reader uses the visible tab, control icon and time readout. The browser work is a custom transfer test. It does not use MobileGym-Bench scores.

## Android checks and optional dependencies

You can repeat the initial launcher decisions using only the research checkout, an extracted release, and the dependencies in `compact/requirements-ort.txt`. From the checkout, pass the directory containing the extracted `manifest.json`.

```sh
python -m descent_gym.launcher_replay /path/to/extracted-model
```

This compares the active and held first steps with the 128 recorded decisions for that model. It does not simulate an official AndroidWorld score. The [record](benchmarks.json) includes the dispatched Clock keys, outcomes and the ungraded attempt. The [schedule](device_clock.py) reconstructs prompts and the randomized order.

- For the disposable arm64 API 35 Calculator, follow [device preparation](../docs/DEVICE.md) and [Android probe compilation](../compact/android/README.md). Prepare the [Calculator reader](../docs/CALCULATOR.md) as well. Use only the local build steps for `classes.jar`, JNI libraries and `probe.dex.jar`. Set `ANDROID_SERIAL=emulator-5674`. Run `python -m descent_gym.native "$G/recovery" test "$G/native"`. The host prepares features. Android runs the network. The driver checks the app state and removes the probe files.
- To time reuse of a single request, set `ANDROID_SDK_ROOT`, build with `sh descent_gym/android/build.sh` and run `python -m descent_gym.timing "$G/recovery" "$G/timing"`. This uses the same disposable emulator. It only replays generated tensors and checks top choices. It never sends UI input.
- The [Clock fixtures](clock_cases.json) contain the exact synthetic prompts and the previous running record. To test the new 64 paired requests with an existing isolated [AndroidWorld setup](../docs/WORLD.md), pass a connected environment, a case from `device_clock.schedule()` and a `Bridge.predict` callback to `device_clock.trial`. Use the account-free DescentWorld33 profile and AndroidWorld [55ddaf5](https://github.com/google-research/android_world/tree/55ddaf5edc6f6c25673aed343907d5b9dca66f84). No hosted inference is needed. The wrapper for running the complete paired and mixed pilots also depends on the separate local `completion` lab for firewall checks, connection management, action mapping and task reset. That lab and earlier private run directories are outside this checkout. The historical `timers` and `settled` commands require the previous paired study. The portable simulations run independently.
- `regression`, `audit`, `joint_export`, `joint_check`, `phrases` and `pilot` are local comparison tools. They use earlier [compact checkpoints and reference files](../compact/ENTRY.md), the [AndroidControl preparation](../docs/DATA.md) or the AndroidWorld lab. A fresh checkout can run the synthetic study without those private artifacts. The public archives have no general tap fallback.
