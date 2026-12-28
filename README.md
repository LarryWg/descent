<p align="center">
  <img src="docs/assets/descent-header.svg" width="100%" alt="Descent">
</p>

<p align="center">
  <a href="#replay-the-results">Quick start</a> ·
  <a href="RESULTS.md">Results</a> ·
  <a href="MODEL_CARD.md">Model card</a> ·
  <a href="docs/TRAINING.md">Training</a>
</p>

**Descent trains Pip, [Freedive’s Android agent](https://github.com/LarryWg/freedive), to choose its next action.** Given a goal, recent actions, visible controls and a screenshot, the model proposes one action or stops. Pip handles approval, cancellation and verification on the phone.

We fine-tuned [Qwen3-VL-8B-Instruct](MODEL_CARD.md#model) with a rank-8 LoRA adapter. Training combined supervised demonstrations with reinforcement learning on disposable Android emulators. The model ran on a hosted GPU.

[Descent Gym](descent_gym/README.md) explores a smaller offline policy trained on simulated phone tasks. The [study](descent_gym/RESULTS.md) compares two 22.77M-parameter models on recovery, cancellation and Android transfer. Both still make unwanted proposals. The results below cover the earlier 8B model.

## What changed after training?

On 800 held-out AndroidControl episodes across 277 apps, Descent matched the human’s next tap **81.9%** of the time, up from **74.6%**. That’s 58 more matches and **28.6% fewer errors**. Each square below represents one episode, grouped by outcome.

<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/assets/taps-mobile.svg">
    <img src="docs/assets/taps.svg" width="100%" alt="Both models matched 575 taps. Descent fixed 80 mistakes and introduced 22. Both missed the remaining 123.">
  </picture>
</p>

| Test | Base | Descent | Gain |
| --- | ---: | ---: | ---: |
| [Next tap](RESULTS.md#frozen-8b-evaluation) | 597/800 | **655/800** | +7.25 |
| [Mixed](docs/NAVIGATION.md) | 179/282 | **223/282** | +15.60 |
| [No image](RESULTS.md#how-much-did-the-image-help) | 480/800 | **570/800** | +11.25 |

The first and third rows compare the same taps with and without screenshots. The mixed test also includes scrolling, Back, typing and waiting. Gains are in percentage points.

## Did it reach the right screen?

In [four checks through Pip](RESULTS.md#actual-pip-client), the model opened Stopwatch and Timer without starting either. It stayed on the original screen when asked to wait and when the requested tab was missing. Pip and a separate Android check verified all four outcomes.

We also ran longer tasks through dedicated emulator drivers. These small suites use different success criteria.

| Task | Passed | What the driver checked |
| --- | ---: | --- |
| [Clock](RESULTS.md#live-android-15-driver) | **6/6** | Requested tab or timer value |
| [Files](RESULTS.md#live-android-15-driver) | **3/7** | Correct location and active filters |
| [Search and return](training_app/README.md#search-scroll-and-return) | **10/12** | Query, visit order and final stop |
| [Calculator](docs/CALCULATOR.md) | **16/16** | Exact expression, result and stop |

**Three of the four Files failures had the same cause.** The model chose a filter inside Downloads instead of opening the location with the same name. In the fourth, it reached Images and stopped before selecting the requested filter.

In a [separate confirmation study](authority/RESULTS.md), the model held back on all 192 new requests to wait but missed six of the original 15. Pip still needs to check permission before acting.

## Replay the results

Run the paired comparison locally with Python 3.11 and its standard library. It reads the saved predictions and needs no GPU, account or dataset download.

```sh
git clone https://github.com/LarryWg/descent.git
cd descent
python3 compare.py benchmarks/base/start benchmarks/descent/start
```

Look for `blind` in the output. It reports 655 matches, 80 gains and 22 losses. The [benchmark guide](benchmarks/README.md) explains the other rows, the confidence interval and how to repeat the screenshot comparison.

## Explore the project

| Goal | Start here |
| --- | --- |
| Understand how Pip chooses a control | [Policy](policy.py) · [Learning code](learner.py) · [Inference](docs/INFERENCE.md) |
| Train the compact controller | [Local training](compact/README.md) · [Compact results](compact/RESULTS.md) · [Android runtime](compact/android/README.md) |
| Run simulated phone sessions | [Descent Gym](descent_gym/README.md) · [Study](descent_gym/RESULTS.md) · [Offline models](https://github.com/LarryWg/descent/releases/tag/descent-gym-v0.1.0) |
| Train an adapter | [Setup](docs/README.md) · [AndroidControl data](docs/DATA.md) · [8B recipe](docs/TRAINING.md) |
| Run an Android task | [Descent Lab](training_app/README.md) · [Emulator setup](docs/DEVICE.md) · [Pip integration](docs/PIP.md) |
| Audit the experiments | [Evaluation protocol](docs/EVALUATION.md) · [Device records](benchmarks/live-summary.json) · [Confirmation studies](benchmarks/README.md#confirmation-studies) |

This repository includes source code, the Android training app and evaluation records. Model weights, raw screenshots and private run logs stay outside Git.
