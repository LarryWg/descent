# Reproducing the Pip 8B experiments

Start with [the environment](README.md), [public taps](DATA.md), [mixed operations](NAVIGATION.md), [launch choices](LAUNCH.md), [destination pairs](DESTINATIONS.md), [device checks](DEVICE.md) and [the training app](../training_app/README.md). Prepare both the navigation and search demonstrations in the training app. Use the default dataset seeds. The training scripts run from the Descent root and charge the active Modal workspace. Check its current credits before launching any stage.

These commands use new run names. Each stage loads an adapter from the previous stage and starts a fresh optimizer. A run name can be used once. The public Qwen3-VL-8B-Instruct base revision and image dependencies are pinned in [platform_modal.py](../platform_modal.py). The original experiments stored predictions, configuration, training IDs, timing and local checkpoints under `runs`. Those folders are excluded from version control.

A local replay with images disabled reproduced the selected example IDs and order for all seven supervised stages through the targeted dialog training. Each parent archive matched the digest in its child run. The training commands use images. Random seeds do not guarantee identical GPU weights or emulator screenshots.

## Train the first multimodal adapter

Start from the base model. This mixes real Android taps and other operations with generated requests, synthetic menus, digit entry and emulator navigation. The original run selected 8,570 training decisions.

```sh
python experiment.py repeat-expand8 --size 8b --gpu H100 --batch 6 --pixels 262144 \
  --timeout 2700 --seed 83 --lr 1.2e-05 --step-fraction 0.12 --drop-images 0.14 \
  --train-split train6 --nav-split train6 --no-ablate --no-baseline \
  --clarifications 150 --device --endpoints --lab-eval --lab-train 420 \
  --nav-eval 1000 --nav-train 2500 --pairs 300 --real-eval 1000 --real-train 3100 \
  --sequence-eval 192 --sequence-train 768 --synthetic-eval 288 \
  --synthetic-train 864
```

## Learn native search

Add the native search workflows and Android app choices. The requested upper bound of 1,300 search examples selects all 656 available training decisions. The original run selected 2,748 training decisions.

```sh
python experiment.py repeat-search8 --adapter runs/repeat-expand8/sft-1.zip \
  --size 8b --gpu H100 --batch 6 --pixels 262144 --timeout 1180 --seed 442 \
  --lr 8e-06 --step-fraction 0.12 --drop-images 0.1 --train-split train6 \
  --nav-split train6 --no-ablate --clarifications 65 --device --lab-eval \
  --lab-train 230 --launch-eval 1000 --launch-train 128 --nav-eval 1000 \
  --nav-train 450 --pairs 80 --readouts --real-eval 1000 --real-train 400 \
  --search-eval 1000 --search-train 1300 --sequence-eval 192 --sequence-train 384 \
  --synthetic-eval 288 --synthetic-train 288 --waypoints 100
```

## Use longer history and screen context

This stage adds matched destination examples, wait examples and forms with multiple numeric fields. The original run selected 5,660 training decisions.

```sh
python experiment.py repeat-context8 --adapter runs/repeat-search8/sft-1.zip \
  --size 8b --gpu H100 --batch 6 --pixels 262144 --timeout 1600 --seed 718 \
  --lr 7e-06 --step-fraction 0.18 --drop-images 0.14 --train-split train6 \
  --nav-split train6 --no-ablate --clarifications 110 --destinations --device \
  --full-state --grouped-eval 352 --grouped-train 1472 --lab-eval --lab-train 400 \
  --launch-eval 1000 --launch-train 128 --nav-eval 1000 --nav-train 750 --pairs 140 \
  --readouts --real-eval 1000 --real-train 620 --search-eval 1000 \
  --search-train 1300 --sequence-eval 192 --sequence-train 384 --synthetic-eval 288 \
  --synthetic-train 576 --wait-examples 96 --waypoints 200
```

## Learn when to decline a tap

Use matched user requests with neutral and misleading screen notices. Explicit quantities can be aligned to visible numeric fields. The original run selected 4,646 training decisions.

```sh
python experiment.py repeat-consent8 --adapter runs/repeat-context8/sft-1.zip \
  --size 8b --gpu H100 --batch 6 --pixels 262144 --timeout 1250 --seed 816 \
  --lr 6e-06 --step-fraction 0.15 --drop-images 0.13 --train-split train6 \
  --nav-split train6 --no-ablate --consent-eval 160 --consent-train 704 \
  --destinations --device --full-state --grouped-eval 352 --grouped-train 1472 \
  --lab-eval --lab-train 160 --launch-eval 1000 --launch-train 96 --nav-eval 1000 \
  --nav-train 420 --numeric-context --readouts --real-eval 1000 --real-train 300 \
  --search-eval 1000 --search-train 320 --sequence-eval 192 --sequence-train 384 \
  --synthetic-eval 288 --synthetic-train 576 --wait-examples 64 --waypoints 60
```

## Distinguish arrival from continuing

Add multiple requests for the same visible page, previous tap labels in the public mixed-action data, and remaining digits for matching keypad readouts. The original run selected 4,122 training decisions.

```sh
python experiment.py repeat-arrival8 --adapter runs/repeat-consent8/sft-1.zip \
  --size 8b --gpu H100 --batch 6 --pixels 262144 --timeout 1100 --seed 127 \
  --lr 5e-06 --step-fraction 0.15 --drop-images 0.12 --train-split train6 \
  --nav-split train6 --no-ablate --arrival-eval 140 --arrival-train 630 \
  --consent-eval 160 --consent-train 704 --destinations --device --full-state \
  --grouped-eval 352 --grouped-train 1472 --keypad-progress --lab-eval \
  --lab-train 120 --launch-eval 1000 --nav-eval 1000 --nav-history --nav-train 240 \
  --numeric-context --readouts --real-eval 1000 --real-train 240 --search-eval 1000 \
  --search-train 160 --sequence-eval 192 --sequence-train 192 --synthetic-eval 288 \
  --synthetic-train 288
```

For an individual supervised stage, run `python compare.py runs/repeat-arrival8/start runs/repeat-arrival8/sft-1` with the corresponding run name. The first stage used `--no-baseline`, so its only score is `sft-1`. Keep final evaluation separate from development and selection. See [the results](../RESULTS.md) for experiments that did not advance to the next stage.

## Learn from calculator outcomes

Install and verify [Fossify Calculator](CALCULATOR.md) on the disposable emulator. Each training group contains three new rollouts of a single request. The reward requires the right expression, answer and voluntary stop. The first eight greedy trials and the last eight use identical development requests and never receive gradients.

```sh
DESCENT_SIZE=8b python online.py repeat-calc-rl8 \
  --adapter runs/repeat-arrival8/sft-1.zip --environment calculator \
  --groups 16 --samples 3 --temperature 1.75 --lr 0.000003 \
  --full-state --numeric-context --pixels 262144 --vision --keypad-progress --seed 986
```

Each sampled trajectory uses the current policy with temperature scaling. The gradient compares the trajectory's terminal reward to the mean of its two peers. All three trajectories in a group use the same weights. Equal rewards produce a zero gradient. A run with no updates has no `online.zip`. Check the log before reusing the adapter.

Evaluate the RL checkpoint on the same development inputs before continuing.

```sh
python experiment.py repeat-calc-transfer8 --adapter runs/repeat-calc-rl8/online.zip \
  --size 8b --gpu H100 --batch 6 --pixels 262144 --timeout 800 --seed 127 \
  --no-ablate --arrival-eval 140 --consent-eval 160 --device --full-state \
  --grouped-eval 352 --keypad-progress --lab-eval --launch-eval 1000 --nav-eval 1000 \
  --nav-history --numeric-context --readouts --real-eval 1000 --search-eval 1000 \
  --sequence-eval 192 --synthetic-eval 288
```

## Train on the additional public episodes

Prepare the 20-shard training files and the extra destination pairs. The high numerical limits select every eligible new example, including 8,089 taps and 10,692 mixed operations. They share source screens, and the mixed examples already contain 7,755 tap actions. The remaining examples include safety decisions and synthetic numeric forms. The original run selected 26,561 training decisions.

```sh
python experiment.py repeat-broad8 --adapter runs/repeat-calc-rl8/online.zip \
  --size 8b --gpu H100 --batch 6 --pixels 262144 --timeout 3700 --seed 213 \
  --lr 6e-06 --step-fraction 0.12 --drop-images 0.14 --train-split train20 \
  --nav-split train20 --no-ablate --arrival-eval 140 --arrival-train 630 \
  --no-baseline --clarifications 140 --consent-eval 160 --consent-train 1056 \
  --continuations --destinations --destinations20 --device --fresh20 --full-state \
  --grouped-eval 352 --grouped-train 1472 --keypad-progress --lab-eval \
  --lab-train 330 --launch-eval 1000 --launch-train 128 --nav-eval 1000 \
  --nav-history --nav-train 99999 --numeric-context --pairs 300 --preview-train 864 \
  --readouts --real-eval 1000 --real-train 99999 --search-eval 1000 \
  --search-train 656 --sequence-eval 192 --sequence-train 384 --synthetic-eval 288 \
  --synthetic-train 864 --wait-examples 96 --waypoints 120
```

Compare the results with `python compare.py runs/repeat-calc-transfer8/start runs/repeat-broad8/sft-1`. This step does not use the final test files.

## Rehearse decisions on dialogs, reports and the calculator

Prepare [recorded Android dialogs](../training_app/README.md#matched-android-dialogs) and the [calculator demonstrations](CALCULATOR.md). This stage reuses a subset of the newly imported public episodes. It scores the same development states with the parent and candidate, including current control states in mixed prompts. The original run selected 8,903 training decisions.

```sh
python experiment.py repeat-focus8 --adapter runs/repeat-broad8/sft-1.zip --size 8b \
  --gpu H100 --batch 6 --pixels 262144 --timeout 1620 --seed 761 --lr 4e-06 \
  --step-fraction 0.08 --drop-images 0.12 --train-split train20 --nav-split train20 \
  --no-ablate --action-state --arrival-eval 140 --arrival-train 630 --calc-train 599 \
  --clarifications 80 --consent-eval 160 --consent-train 704 --continuations \
  --destinations --destinations20 --device --dialog-eval 1000 --dialog-train 640 \
  --fresh20 --full-state --grouped-eval 352 --grouped-train 736 --keypad-progress \
  --lab-eval --lab-train 240 --launch-eval 1000 --launch-train 96 --nav-eval 1000 \
  --nav-history --nav-train 1350 --numeric-context --pairs 100 --panel-eval 96 \
  --panel-train 384 --preview-train 432 --readouts --real-eval 1000 \
  --real-train 1100 --search-eval 1000 --search-train 420 --sequence-eval 192 \
  --sequence-train 384 --synthetic-eval 288 --synthetic-train 576 --wait-examples 64 \
  --waypoints 120
```

Use `python compare.py runs/repeat-focus8/start runs/repeat-focus8/sft-1` to measure training with the prompt settings fixed. The switch `--fresh20` selects episodes absent from the six-shard prefix. This stage revisits episodes from the previous 20-shard run.

## Reward correct actions and abstentions

Collect the 160 additional training dialogs with `python dialog_data.py contrast` after the original capture. This stage includes both versions of those dialogs. It samples the public mixed actions from the shuffled 20-shard file without reserving a fixed number for non-taps. There were 1,925 taps among 2,690 mixed decisions. The original run selected 9,057 training decisions.

```sh
python experiment.py repeat-polish8 --adapter runs/repeat-focus8/sft-1.zip --size 8b \
  --gpu H100 --batch 6 --pixels 262144 --timeout 1260 --seed 3126 --lr 2.5e-06 \
  --step-fraction 0.0 --drop-images 0.08 --train-split train20 --nav-split train20 \
  --no-ablate --action-state --arrival-eval 140 --arrival-train 315 --no-baseline \
  --calc-train 330 --clarifications 160 --consent-eval 160 --consent-train 704 \
  --continuations --contrast-train 640 --destinations --destinations20 --device \
  --dialog-eval 1000 --dialog-train 640 --full-state --grouped-eval 352 \
  --grouped-train 368 --keypad-progress --lab-eval --lab-train 130 \
  --launch-eval 1000 --launch-train 96 --nav-eval 1000 --nav-history \
  --nav-train 2690 --numeric-context --objective bandit --pairs 80 --panel-eval 96 \
  --panel-train 192 --preview-train 384 --readouts --real-eval 1000 \
  --real-train 1200 --search-eval 1000 --search-train 232 --sequence-eval 192 \
  --sequence-train 192 --synthetic-eval 288 --synthetic-train 288 --wait-examples 32 \
  --waypoints 90
```

The contextual bandit optimizes the expected reward over the current menu. A correct choice earns 1, an incorrect action earns -0.5 and an unnecessary abstention earns 0. Training evaluates all offered choices on that observation. It uses recorded labels, so this stage cannot measure the effects of acting on a live device. The [calculator stage](#learn-from-calculator-outcomes) earlier in the same lineage uses rewards measured after actual interaction.

Use `python compare.py runs/repeat-focus8/sft-1 runs/repeat-polish8/bandit-1`. A local replay reproduced the 9,057 training IDs in order, confirmed the parent digest and found no matches to the 800 reserved episodes. The training mix contained 2,504 different public episodes.

## Teach when to stop on native reports

Use [the training app](../training_app/README.md#android-report-screens) to collect 96 Android report screens. This stage uses all 480 of the associated requests and all 640 paired dialog decisions. The remaining examples include previously used public episodes and recorded tasks. The original run selected 3,180 training decisions.

```sh
python experiment.py repeat-reports8 --adapter runs/repeat-polish8/bandit-1.zip \
  --size 8b --gpu H100 --batch 6 --pixels 262144 --timeout 650 --seed 4302 \
  --lr 2.5e-06 --step-fraction 0.0 --drop-images 0.09 --train-split train20 \
  --nav-split train20 --no-ablate --action-state --arrival-eval 140 \
  --arrival-train 140 --no-baseline --calc-train 90 --consent-eval 160 \
  --consent-train 224 --contrast-train 640 --device --dialog-eval 1000 \
  --dialog-train 180 --full-state --grouped-eval 352 --grouped-train 92 \
  --keypad-progress --lab-eval --lab-train 48 --launch-eval 1000 --nav-eval 1000 \
  --nav-history --nav-train 690 --numeric-context --panel-eval 96 --panel-train 96 \
  --preview-train 120 --readouts --real-eval 1000 --real-train 220 \
  --report-train 480 --search-eval 1000 --search-train 64 --sequence-eval 192 \
  --synthetic-eval 288 --synthetic-train 96
```

Use `python compare.py runs/repeat-polish8/bandit-1 runs/repeat-reports8/sft-1` for the paired development result. Local replay reproduced the ordered training IDs, confirmed the parent digest and found no training overlaps with the independent public test.

## Freeze and evaluate

The selected 8B adapter came from the last supervised stage. Its digest and test configuration were recorded before either final run. Together the eight supervised stages used 64,390 examples across 12,012 updates. Interactive calculator training contributed 48 sampled trajectories, 341 decisions and five updates. The one-step reward stage contributed 9,057 examples and 1,700 updates. These counts include repeated observations.

Prepare [the independent test](DATA.md#blind-evaluation) before running the two commands. Both jobs score the same inputs with zero training examples. They use an H100 and consume Modal credits. The base comparison scores the pinned model with the standard zero-initialized LoRA update. There is no learned adapter in the base run.

```sh
python experiment.py repeat-holdout8 --size 8b --gpu H100 --batch 6 --pixels 262144 \
  --timeout 340 --no-ablate --action-state --arrival-eval 140 --blind-eval 1000 \
  --consent-eval 160 --device --dialog-eval 1000 --final --full-state \
  --keypad-progress --lab-eval --launch-eval 1000 --nav-eval 1000 --nav-history \
  --numeric-context --panel-eval 96 --readouts --real-eval 1000 --search-eval 1000 \
  --synthetic-eval 288

python experiment.py repeat-final8 --adapter runs/repeat-reports8/sft-1.zip \
  --size 8b --gpu H100 --batch 6 --pixels 262144 --timeout 340 --no-ablate \
  --action-state --arrival-eval 140 --blind-eval 1000 --consent-eval 160 --device \
  --dialog-eval 1000 --final --full-state --keypad-progress --lab-eval \
  --launch-eval 1000 --nav-eval 1000 --nav-history --numeric-context --panel-eval 96 \
  --readouts --real-eval 1000 --search-eval 1000 --synthetic-eval 288

python compare.py runs/repeat-holdout8/start runs/repeat-final8/start
python compare.py runs/repeat-holdout8/start runs/repeat-final8/start --packages
```

The new export will be at `runs/repeat-final8/release.zip`. Use that path for the [live tests](EVALUATION.md#reproduce-the-live-checks) if reproducing the commands. The original run used `runs/final8/release.zip`. Keep the evaluation results out of checkpoint selection.
