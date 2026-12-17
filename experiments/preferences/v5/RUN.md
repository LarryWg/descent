# V5: balanced outcome preference pilot

V4's fixed training schedule contained 36 X-over-action, 7 action-over-X,
and 21 action-over-action pairs. The asymmetric direct push toward abstention
was a plausible hypothesis for its collapse, not established causation.

V5 restarts from the original V3 adapter, not V4. It uses 64 distinct
train-only prompts, interleaving 32 oracle-verified action/X and 32
oracle-required X/action pairs in fixed family rotation. The objective is
single-token DPO (beta 0.2 versus frozen V3 reference odds) plus 0.1 times
chosen-symbol negative log likelihood over the current offered tokens and X.
AdamW fixed learning rate 5e-6, weight decay zero, seed 7320. The smaller
update size and anchor were preregistered together; do not ascribe any
difference to one change without an ablation. The extended V4 prompt bytes
are unchanged. No hidden state, reward, or label is sent as input.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v
python3 preference.py --pairs /path/to/canonical/preferences.jsonl --output fresh-plan
/path/to/local/mlx/python preference.py --pairs /path/to/canonical/preferences.jsonl \
  --model /path/to/cached/base --adapter /path/to/v3/adapter \
  --output v5-final --train > v5-final.log 2>&1
```

This is supervised preference post-training on terminal simulator-derived
pairs, not on-policy RL and not a device action policy. Equal sampling across
strata is a lab intervention, not a deployment prior. A matched fresh holdout
must check correct completion, wrong actions and abstention independently.
