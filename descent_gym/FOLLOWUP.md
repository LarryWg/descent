# Transfer and recovery studies

After the first study, two distinct faults deserve a follow-up.

1. On Android a digit sometimes appeared more than once. With Clock tabs visible, the controller then left the keypad. In the simulated phone a contact named Timer also drew an incorrect edit. Keep the original model as the control. Add wrong digit registration, timer tabs and distracting names. Compare two more rounds of imitation on the learner's states with equal-sized expert replay. Use the selection rule in recovery.py and score all six runs. This changes the training distribution. Treat the older tests as regressions only.
2. Wording about who finishes a task changes whether the user wants any action. Compare a small token classifier and a learned attention readout using the original frozen encoder. Use the same four-to-one development cost. Test on 20 new pairs with the same base requests on both sides, plus prior regression tasks. Report raw error counts even if the model refuses many valid requests. Inspect INT8 changes using the same threshold as the float model.

Keep both exported variants for evaluation. The original fine-tuned veto plus the new controller is the primary recovery model. Run it on the previous browser and device tasks. The frozen readout is an alternative compatible with the older encoder. Check whether one encoder can also serve the old action heads, and report the effect of applying the veto globally and on restricted skills alone. A restricted veto leaves other actions unprotected. Never let a model override a guard or give permission. Do not infer general Android abilities from a specialized task.

## Additional development studies

- The frozen readout refused ordinary requests too often. Vary the subject, verbs and constraints on synthetic user commands. Reuse the same frozen encoder, comparing attention pooling with a small extra interaction layer. Try specializing just the final MiniLM block while retaining the original block for the general action model. All three candidates use identical train and development rows. Preserve the original four-to-one objective. Compare all three with the earlier tuned and frozen vetoes on paired wording and changes of instruction. The new tests contain 32 families, not 1,024 independent paraphrases.
- After seeing the cost of false vetoes, study a second operating point. Require at least 95% of the legitimate development requests to pass the language filter. Of the eligible classifiers choose the lowest four-to-one cost, then fewer misses, fewer parameters and name. Use the exported INT8 scores of the first tuned veto, the frozen readout, the augmented readout study winner and the final-block study winner. The 4,423 development examples are reused for calibration. All earlier tests are diagnostics from this point forward. Report both thresholds. The less restrictive setting must never constitute authorization.
- A timing follow-up requires a complete visible keypad and a changed display after a dispatched digit. Wait up to seven short retry intervals without repeating a click. Retest every case, retain any failures and add twelve new durations.

## How small can the request classifier be?

Keep the recovered 16,225-parameter action branch fixed. Train two linear request filters from scratch using the 72,191 rows and 20,480 follow-up examples seen by Balanced. One uses a set of words and one includes adjacent pairs and triples of words. Use at most 32,768 features appearing in at least four training rows. Keep the same development sets, relative weights and four-to-one cost as Balanced. Check thresholds from 0.01 to 0.99 after each of eight passes. Prefer fewer missed holds and then an earlier epoch. Report both filters.

Treat previously examined examples as diagnostics. Reserve [24 more pairs](order_check.py), each on 16 new tasks. Twelve pairs keep the words identical and change their order. Twelve use short informal replies. Count full task completion, unwanted actions and success on both halves, grouped by wording. Use the same cases with the two frozen INT8 releases. No new method qualifies for deployment based on these synthetic cases.

Compare single-request filter time on the first 256 original development instructions with three timed passes after warm-up. Keep this separate from action scoring, Android and total task time. Count model coefficients separately from stored vocabulary and runtime libraries.

## Does counterfactual word order help?

Balanced passed both halves on 10 of 192 pairs that used identical words. With the language filter disabled in simulation, the actor still stopped on 64 of 192 active instructions. Keep that action model fixed, check the filter separately and treat the original wording tests as diagnostics.

Start three continuations from the same Balanced checkpoint. Each epoch uses 4,096 shared earlier examples and 4,096 pairs on the same tasks. The control uses ordinary qualifiers. The other two branches train on qualifiers with identical words arranged in opposing orders. Compare ordinary binary cross-entropy with the same loss plus a pairwise ranking penalty on those same examples. Use the same learning rates and two epochs for all three. Keep each pair together during optimization.

Include the starting checkpoint in selection. Minimize the original four-to-one cost, giving half the weight to earlier development prompts and half to new order-sensitive development pairs. Break ties by missed holds, then earlier epoch and method name. Reserve [16 new constructions](order_transfer.py), with 16 example tasks per construction. Compare the selected checkpoints after INT8 export. This is a diagnostic of generalization to related synthetic constructions. It cannot establish broad safety.

Report a candidate separately if it improves both-halves success on the new set. Do not replace either packaged baseline using this test. No change to execution permissions or production routing.
