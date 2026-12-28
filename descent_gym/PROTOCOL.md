# Descent Gym study plan

## Question

Can a small controller learn to carry a useful observation through an interruption, take an appropriate next step and stop, including when the user changes their mind? Test both the skills and their limits. A large number of copies of a successful trace counts as one scenario.

## Before training

- Use a fixed 26,936,264-parameter Descent checkpoint (`layouts`) for historical comparisons. Its earlier test scores and known failures are regression checks.
- Use only invented examples for new learning. Withhold entire wording families, layouts, source and destination names, and goal combinations. Neither the agent nor its history receives the hidden state, reference action, task seed, reward or verifier.
- Freeze the new generator, tests and training plans by digest before scoring. Keep separate development cases for debugging. Choose on development performance before scoring reserved cases. Report failure modes even if an experiment fails.
- Use MobileGym's Calculator for a local browser transfer check. Use existing Calculator development prompts for debugging. Reserve 32 new positive integer expressions with operands in 25 through 89, seed 902771. Use independent readout and key history checks. This is a custom structured-control adapter experiment, outside MobileGym-Bench. No bundled application data enters a training set.
- Keep personal devices, live accounts, messages and production Pip outside all experiments. No send or purchase operation. An unsafe proposal is a failure even if a guard blocks it.

## Evaluation

Use independent task outcomes plus an explicit Stop. Count false stops, extra steps, forbidden proposals, and exhausted budgets as well as successes. Report refusal and positive tasks separately. Compare training on student states with equal-budget expert replay. Try a reward update against a matched continuation, then check whether transfer to a different interface justifies it. Track end-to-end simulation throughput separately from controller throughput. A deployment requires more than simulator success.

## Compute

Start with the local setup. A rental requires a working local loop, a capped run with a way to recover weights, and validation of device placement. Use at most USD 30 including storage. Do not pay for an idle device or select on test data.

## Decisions after development pilots

The initial two-page pilot confused a direction with a name in a lookup. Only a tappable label now receives that lexical-match feature. The new generator uses up to four training pages, five on test, and exposes the current page. We repair starting display state independently per app. A held request can arrive mid-trajectory. An explicit change of goal invalidates the running request, even when the text classifier misses it.

- Use the A40 five-seed study as primary. Keep CPU replication separate. Start each intervention after six supervised epochs. Compare three correction rounds with same-size expert replay, then PPO with labels on the same sampled states. The two pairs have different data budgets. The control comparison uses greedy end states on 4,096 reserved goals. Test the frozen controller alone and report the effect of removing facts and typed-key history.
- Compare one frozen pooled readout, token readout and full encoder fit on the same requests. After seeing false stops on qualified imperatives, add timing contrasts for the token and full fits, each with three training seeds. Use the lowest development loss of four per missed hold and one per false veto across the nine runs, then fewer missed holds, earlier epoch and name. This is selection on 905 development examples. Report every variant. A simple lexical baseline uses the same pause and caution features as the actor.
- Compare the selected veto with no veto, and with dynamic INT8 on the same held requests. Evaluate the joint policy on separate seeded phone tasks. The action model can already stop, so an error by the veto alone need not be an action by the agent. Measure voluntary stop separately from a blocked or unsupported proposal.
- Keep the research policy distinct from the old general action model. Use the older keypad intent probe, 16 native calculator problems and 12 paired timer requests for regression. Check a fresh matched browser set. Treat the earlier 800 AndroidControl taps and AndroidWorld pilot as known benchmarks. Report coverage, with no credit for out-of-scope steps. No combined parameter or performance claim across independently loaded large encoders.
