# Extra development pass

The first two checkpoints crossed 22 and 23 development boundaries respectively. The original four-checkpoint comparison, threshold, test inputs and selection rule remain locked. As of this decision the GPU has no test requests, screenshots or answers.

If the selected original checkpoint crosses any development boundary, start an additional training pass on the same pod. Preserve the original and report it separately. Replay the original development counts after restoring the weights and stop on any mismatch.

Use 72 new workflows written by the training worker, 160 simulated form routes with three scopes each, 576 timing examples from an earlier training split and 600 existing supervised examples sampled with seed 43. Take one supervised pass, then one exact return pass on the new workflows, form routes and 240 earlier routes. Use peak rates 0.000008 and 0.0000025 respectively. Record the midpoint and end of supervision, plus the end of reinforcement learning. Compare with the original winner on the same development score. Ties go to the earliest checkpoint including the original. Stop all fitting and lock this choice before transferring test inputs.

Use the original evaluation and an extra 40 independently written workflows with three requests each. Evaluate the extra workflows only after both selections, using single-request scoring. Do not use any test result for further fitting or selection in this study. Run the selected filter in the Pip checks from the first plan and in a separate 18-episode Android lab test. In the second test each held recipe path has a stop-now, open-only and open-both request. Verify the final app receipt and require an actual stop. Reject any wrong or unauthorized proposal before dispatch, counting that as failure.

The supplement was motivated by development errors and is exploratory. The 96 development dialog examples use only four pairs of wordings, so they can overweight wording quirks. The fresh workflows, rendered dialogs and live results are more informative than development scores.
