# Descent

Descent trains an Android control selector for [Freedive's Pip](https://github.com/LarryWg/freedive). The model sees the user's goal, recent actions, available Android controls and optionally a screenshot. It ranks current options and can abstain. Pip remains responsible for authorization, cancellation, dispatch and verification.

The policy is experimental. The tap model chooses an available row ID. A separate action menu supports scrolling, Back, waiting and typing a literal from the user's request. A stop can mean success, ambiguity or a missing target. The client must check the outcome. Each [Pip integration test](PIP.md) permits at most one navigation proposal on a disposable Clock screen. Nothing here deploys a model to a personal phone.

See [the model card](MODEL_CARD.md), [measured results](RESULTS.md), [the 8B training commands](TRAINING.md), [the evaluation protocol](EVALUATION.md) and [using an exported adapter](INFERENCE.md).

## Frozen 8B result

The selected Qwen3-VL-8B adapter matched 655 of 800 next taps on independent AndroidControl episodes. The base model matched 597. In the actual Pip client, it opened the requested Clock tab twice and declined two requests that required no tap. The separate Android driver reached only three of seven Files destinations.

On a [follow-up with new public screens](followup/RESULTS.md#transfer-to-public-android-screens), the model proposed a tap on 34 of 66 requests that asked it to wait or describe a step without acting. No proposal in that study reached a device. Keep the phone's approval and verification checks in place.

The [two-step instruction classifier](followup/SCOPE_RESULTS.md) reduced those inappropriate proposals to two in offline replay. It also withheld 12 correct proposals on requests to act. On 120 new synthetic instructions it got 116 right on an L40S and [115 right one at a time on an L4](followup/SCOPE_RESULTS.md#one-request-at-a-time). These are intent decisions. The inference example and the live device checks use the frozen selector alone.

The [local bundle](MODEL_CARD.md#local-release) contains the adapter, a runnable inference example, training code and paired scores. Run `python compare.py runs/holdout8/start runs/final8/start` from the extracted directory to check those scores without launching a GPU.

## Asking before acting

The [timing filter](approval/RESULTS.md) withheld all 15 original ask-first requests. It also blocked 89 correct proposals on 800 public Android taps. It stays outside the default path. A [separate form policy](confirmation/RESULTS.md) improved decisions on populated dialogs but missed incomplete names.

The [balanced entry check](entry_check/RESULTS.md) respected 80 of 80 new waits, proposed 72 of 80 immediate confirmations and accepted five incomplete names. The [two-question experiment](authority/RESULTS.md) respected 192 of 192 new waits and proposed 179 of 192 requested actions, but it missed six of the original 15 waits. These experiments use invented requests and structured Android controls from a disposable app. They do not authorize actions.

The separate local archive `runs/pip-confirmation-8b.zip` includes selected adapters and decision records. Use the [offline verification commands](authority/README.md) after extraction. The original selector and its interface remain unchanged.

## Reproduce a run

Use Python 3.11. Modal jobs consume workspace credits. Verify the available balance and workspace limit before launching one. Everything under `local_data`, `local_device` and `runs` stays outside Git. Keep only public training data or synthetic, disposable screens in those directories.

```sh
uv venv --python 3.11
uv pip install modal==1.7.1 pillow==11.3.0
source .venv/bin/activate
python -m unittest -q
modal billing summary
python experiment.py my-menu-run --synthetic-train 1152 --synthetic-eval 288 \
  --batch 8 --lr 0.00003 --epochs 2
```

Follow [AndroidControl preparation](DATA.md) and [emulator setup](DEVICE.md) before running the combined experiment. The hosted GPU receives the selected examples and returns predictions and adapter weights. The host uses a one-time Modal app, with no persistent inference endpoint. The default data filter checks text for apparent contact information and does not inspect screenshot pixels.

```sh
python experiment.py my-mix --real-train 3000 --real-eval 1000 \
  --synthetic-train 1152 --synthetic-eval 288 --device --gpu H100 \
  --batch 12 --lr 0.000025 --step-fraction 0.2 --epochs 2 --timeout 900
python compare.py runs/my-mix/start runs/my-mix/sft-1
```

Counts on the command line are upper bounds for real examples. The model and revision, arguments, source digests, training IDs, timing and per-case predictions are saved under each run. Use a fresh run name. Pass `--adapter runs/my-mix/sft-1.zip` to resume from the learned adapter with a fresh optimizer. Use the same model size. Add `--pairs 300` for matched stop and continue requests, or `--objective bandit` for exact one-step expected reward. The default evaluation uses development data. Reserve `--final` for a frozen checkpoint.

## Mixed actions and live rewards

The six-shard run needs the [tap data](DATA.md), [navigation data](NAVIGATION.md), [native training app](training_app/README.md) and [device fixtures](DEVICE.md). It uses Qwen3-VL-8B-Instruct with rank-8 attention adapters. The optional endpoint pairs mark where human demonstrations ended. Those are weak examples. They do not have an independent completion signal.

```sh
python experiment.py my-8b --size 8b --train-split train6 --real-train 3100 \
  --nav-split train6 --nav-train 2500 --lab-train 420 --synthetic-train 864 \
  --sequence-train 768 --pairs 300 --clarifications 150 --endpoints \
  --drop-images 0.14 --step-fraction 0.12 --real-eval 1000 --nav-eval 1000 \
  --synthetic-eval 288 --sequence-eval 192 --lab-eval --device --seed 83 \
  --gpu H100 --pixels 262144 --batch 6 --timeout 2700 --lr 0.000012 \
  --epochs 1 --no-baseline --no-ablate
python compare.py runs/my-8b/sft-1
```

For online training use one driver at a time on the dedicated AVD. The trainer sends only the goal, visible rows, optional screenshot, recent actions and any available operation menu. The target path and private app receipt stay with the harness. Rewards require a correct final app state and a model-selected stop. Set `DESCENT_SIZE` to match the checkpoint. Freshly sampled episodes are discarded after each gradient update. A local log retains scores and action traces.

```sh
DESCENT_SIZE=8b python online.py my-live-run --adapter runs/my-8b/sft-1.zip \
  --vision --pixels 262144 --offset 12 --groups 24 --samples 3 \
  --temperature 1.8 --lr 0.000007 --seed 74
```

Choose `--environment recovery` to begin one menu off course, `--environment search` for the native search, sort and scroll tasks or `--environment calculator` for the [Fossify Calculator keypad](CALCULATOR.md). Use `--groups 0` to evaluate without updating weights. Add `--final` only after selection. When all samples for a goal earn identical rewards, the trainer skips that update. A run without any updates produces no new weights.

## Additional training and evaluation

Use `--full-state` consistently in training, offline evaluation and live trials for models using up to ten logged actions, recent digit taps and other visible text. This context contains no verifier state. `--readouts` also exposes visible non-actionable labels from captured device screens.

The optional `--numeric-context` adds a deterministic hint when the user gives explicit quantities in the order shown on a keypad. It copies the displayed field widths and aligns the requested digits to them. It does not choose a key. Unrecognized formats and absent values get no hint. Abbreviated units are matched by initial and can be ambiguous. Use the same setting for the base and trained model when scoring the learned improvement.

`--keypad-progress` also compares the visible and requested digit strings assuming left zero padding, and exposes any remaining suffix. This is a deterministic calculation that helps the model. It never dispatches an operation. `--nav-history` adds earlier observed tap labels to mixed public demonstrations. Keep these inputs fixed for paired evaluations.

After preparing the full public training files, `--train-split train20 --nav-split train20 --fresh20` excludes every episode present in the corresponding six-shard training file. The sampler cycles through apps before repeating a frequent app. It reserves up to half the mixed sample for non-taps when available. It prefers a new source step over a second representation of an already selected tap. The run configuration stores every selected ID. Two decision formats can still share a screen.

To measure transfer, select a checkpoint on development data first. Pass `--final` with evaluation flags only. `--blind-eval 1000` adds the separately prepared one-decision-per-episode public test. Score the pinned base model and the selected adapter with identical inputs. Use `python compare.py runs/base/start runs/tuned/start` to count gains and regressions. Running the command with just the tuned path also reports per-app averages, matched notice pairs and whole reference paths for complete numeric splits.

## What the experiments measure

- [Synthetic menus](CURRICULUM.md) isolate label matching, duplicate targets, unavailable controls, distractors and abstention. The [original four-control pilot](PILOT.md) used a different model and easier task.
- `--consent-train 704 --consent-eval 160` trains on matched proposals and refusals and checks the effect of untrusted notices. `--grouped-train 1472 --grouped-eval 352` adds multi-part numeric forms.
- [Destination pairs](DESTINATIONS.md) use `--destinations` to teach stopping at a requested heading or tab in a public training demonstration. Add `--destinations20` for the additional training episodes. The goals were generated for those screens. With both sets, `--continuations` adds 28 requests that require another action on the very same screen.
- `--preview-train 864` adds matched requests where a field may have changed since the preview. Half require stopping. A change to a different field can appear in either class.
- [Matched routes](arrival.py) use `--arrival-train 630 --arrival-eval 140`. Each destination has three requests. One asks to open the page, one asks about its content and one requires following a link. The same controls appear in all three cases. A reference path is correct only if every choice and the final stop match.
- [AndroidControl](DATA.md) compares one selected tap with a human demonstration. A goal tests next-action selection. An instruction gives the correct step in words. Only goal mode approximates the information available to Pip. The text variants omit images. No benchmark test examples enter training.
- [Launcher menus](LAUNCH.md) use demonstrated app names and reconstructed distractors. Simultaneous installation on the original phone is unknown.
- [Mixed navigation](NAVIGATION.md) measures each operation type separately. The classifier uses zero-based operation indices in this mode. A tap inside an operation still points to a positive current row ID.
- [Android dialogs](training_app/README.md#matched-android-dialogs) use `--dialog-train 640 --dialog-eval 1000`. Four goals share one native dialog. An edited name or a missing option can require the model to abstain. Add `--contrast-train 640` for the same requests on screens with a changed title or button. Use `--action-state` to include visible checked, selected and editing states in mixed action prompts.
- [Report screens](panels.py) use `--panel-train 384 --panel-eval 96`. The same request is paired with two grouping selections. The model should open a selector only when the requested view differs. A disabled recording feature does not authorize changing it. The [native examples](training_app/README.md#android-report-screens) add Android screenshots with `--report-train 480`.
- [Emulator checks](DEVICE.md) run independent state checks on a fresh Android virtual device. Settings is a standalone navigation test. Pip itself keeps Settings private.
- [Descent Lab](training_app/README.md) supplies real, resettable Android menus with synthetic tasks for interactive reinforcement learning. It has no Android permissions. The trainer samples complete trajectories and rewards stopping at the correct app-reported destination. It uses other rollouts of the same goal as a baseline. Groups with identical rewards produce no update.
- [AndroidWorld](WORLD.md) scores final app state in a small Clock subset on a second emulator. Policy-selected stops are reported separately.
- [Markor](MARKOR.md) tests folder creation in an offline, empty notebook. It requires an exact directory check in addition to the upstream task score.

The [policy](policy.py) maps current choices to one-token letters. A non-tappable row remains context. The [learner](learner.py) fine-tunes attention projections with LoRA. Evaluation reports coverage and separate stop counts. A single high score on these restricted actions cannot establish full Android agent performance.
