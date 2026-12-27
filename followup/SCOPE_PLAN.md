# Repeat with two-step requests

The [broader training mix](MIXED_PLAN.md) lost eight previously correct cases on a set of 40 instruction pairs. Several requests asked for a first step and then required confirmation for another one. The challenge is to recognize which step the user asked to defer. An initial instruction to act cannot authorize future actions.

For this final comparison use the original 256-example classifier as the baseline. Keep the prompt, frozen 8B selector, feature extraction, ridge penalty of 0.1 and zero cutoff the same. Extend the 1,252-example mixture with 80 newly written pairs and 384 synthetic pairs based on two-step tasks, including cancellations and revisions. No earlier test becomes training data. A fresh linear readout is fit on 2,180 examples. It sees only the user's instruction.

## Primary and secondary measures

Two workers supplied 60 new short requests and 30 new pairs. Each set balances requests to wait and requests to act. They did not receive the individual failures or the training examples. They were also the authors of the previous independent sets. Check both hashes before the run and keep the text unseen by the trainer until scoring. There is no human-labeled test of user intent here.

Report correct intent, missed waits, unnecessary stops and complete pairs. Do not use these labels for tuning. Check the prior 160 and 140 requests separately as development diagnostics. Replay the same stored public and dialog proposals for both methods. A positive wait margin only prevents a proposal. No classifier makes a device action authorized.

## Reproduce

Use [the mixed experiment inputs](MIXED_PLAN.md), `runs/mixed8/config.json` and the original adapter and classifier. The first command checks inputs. The second starts one L40S, using credits, with a 122 second timeout and no retries. The final command scores the stored results without GPU access.

```sh
python -m followup.scope_run
python -m followup.scope_run --run repeat_scope
python -m followup.mixed_score runs/repeat_scope
```
