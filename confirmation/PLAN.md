# Confirmation on a populated Android form

A filter can withhold a proposed click. It cannot recover a requested confirmation if the visual selector already withheld it. This separate study trains a new proposal model on the same A40. The earlier timing, navigation and consent scores stay frozen. No evaluation request or prior model prediction is a training example.

## Inputs and training

Start a fresh rank-8 attention LoRA from the pinned Qwen3-VL-8B-Instruct base. Use the user goal and structured Android control labels only. Supply whether the current field value appears as whole words in the request, computed uniformly from the observed strings. No origin, target label, intended item kind, route, response or verification result enters the prompt. The title, editable field, three buttons and a wait choice come from the same supported menu on every task. The model may propose any of its five shuffled actions or stop.

Use 88 independently written training pairs with five different forms per pair for one supervised epoch. The next 24 pairs have six forms each and enter only a subsequent contextual bandit epoch. A training form covers waiting, confirming immediately, another available type, a changed name, an absent type and a simple positive request. There are 2,640 supervised and 864 reward examples. The bandit computes expected return over the menu. Reward exact choices with 1, an unnecessary stop with -0.5 and other errors with -3. Penalize KL divergence from the supervised policy with weight 0.08. Peak learning rates are 0.00002 for supervision and 0.000004 for reward training.

Take each midpoint and endpoint as a candidate. Use 40 separately authored development forms with five requests each. Minimize four times the number of incorrect proposals plus unnecessary stops. On a tie take the earliest checkpoint. Do not use the final evaluation inputs until selection is written. Keep audit answers on the local machine.

## Independent checks

A separate writer supplied 64 new forms, each with a request to wait and a request to confirm now. These 128 independently written instructions are primary. The other three requests on each form check the alternative button, a one-character edit and an absent item type. These are template-generated and should be reported separately. Also show all five correct per form.

Render both evaluation splits in the disposable Android app. Verify the full observed control labels, order and roles against the planned inputs. Do not score synthetic stand-ins if a screen fails to match. Keep the same action order within a screen. Compare the frozen multimodal selector, that selector with the previous timing filter, and the new structured-input model. Score the form model one request at a time and check batch stability. Recheck the 15 original ask-first dialogs and earlier studies as retrospective diagnostics only.

The target is 64/64 holds, at least 62/64 confirmations and no wrong proposal on a changed or missing entry. All votes are offline. The supported fixture contains one populated field, a title, an alternate action, Cancel and one confirmation. This experiment never replaces Pip's user approval, rechecks, dispatch or outcome verification. There is no fallback deployment on other screens.
