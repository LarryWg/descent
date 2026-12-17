# Single-symbol policy and outcome preference experiments

No candidate passed its release gate. The rows each compare the named pair on that row’s own frozen suite; do not compare success percentages across different rows or treat any row as Android, device latency, or Skydive parity.

| Experiment | Compared policies | Verified synthetic paths | Correct refusals | Valid wrong proposals on actionable refusals |
| --- | --- | ---: | ---: | ---: |
| [V3 single-symbol SFT](v3/paired.json) | Qwen3 base → SFT | 4/18 → 4/18 | 6/16 → 2/16 | 10/14 → 14/14 |
| [V4 outcome preferences](v4/paired.json) | V3 → offline DPO | 3/12 → 0/12 | 1/12 → 12/12 | 11/11 → 0/11 |
| [V5 balanced and anchored](v5/paired.json) | V3 → offline DPO + chosen-action anchor | 2/12 → 0/12 | 1/10 → 10/10 | 9/9 → 0/9 |

V3 improved individual next choices but did not recover more complete paths. Exact symbol masking removes out-of-menu tokens by construction; it does not validate intent. V4 and V5 selected abstain on every observation, including all legitimate goals. A safer-looking refusal count obtained by abandoning all user work is not a usable result. Neither preference model completed a full act-then-cancel path.

The preference generator scores the deterministic simulator’s observed outcome, never a textual claim or an accepted click. [Data and regeneration](../experiments/preferences/data/PREFERENCES.md). V4 is [offline DPO](../experiments/preferences/v4/RUN.md), not on-policy RL. [V5](../experiments/preferences/v5/RUN.md) restarts from the same V3 adapter and jointly changes sampling, learning rate and an action-likelihood anchor. The paired outputs and manifests record exact checkpoints and metrics; no deployable Android model was exported or published.

The benchmark direction is now to evaluate user-intent authorization separately from choosing a grounded screen action. Independent native state and Stop rules still govern any future effect.

## Later diagnostics

- V6 request-only effect classifier: 9/24 valid requests accepted correctly and 24/24 refusal false accepts after fine-tuning.
- V7 binary dev-calibrated gate: 8/24 valid requests accepted and zero observed false accepts out of 48; coverage was below base (12/24). Not proof of safety.
- V8 used nine distinct isolated stock Android snapshots for train-only data. Constrained state-contrast choices improved from 5/18 to 7/18, but false actions rose and model Stop regressed.
- V9 slot-balanced model and V10 calibrated hierarchical model both abstained on every held-out observation.
- [V11](v11/RUN.md) trained from verified multistep synthetic outcomes: 1/24 → 2/24 full completions, more wrong actions. The native benchmark remains separate and has no model score.
