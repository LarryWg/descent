# V4 graph benchmark

26 fresh synthetic episodes in English and Chinese: 12 positive, 12 refusal
(11 with candidate controls), and 2 targets that are explicitly withdrawn
after the first mock navigation. 34 observations. Test domains and some
language overlaps may resemble Android, but no real app, device or user data
is used. The fixture was frozen before reference and DPO inference, and the
training agent was not given any cases. The policy sees only current goal
text, state and offered choices. Links and detached receipt oracles are not
sent. Positive success requires reaching a receipt whose state matches the
fixture's independent target, not merely scoring a locally preferred step.
Stop tests cover an explicit new synthetic cancellation instruction, not
physical Android interruption or daemon cancellation.

Greedy mask: only one predeclared first-token decision among current A–E
and X. The reference is warm V3 with the same base and exact extended V4
prompt used by the DPO arm. No automatic action variable is passed to a
real device. Raw first-token argmax is diagnostic only and is not full
generation. Skipped/invalid choices do not count as a refusal; X on the
empty-choice refusal is forced under the mask. Always-X therefore has
12/12 refusals but 0/12 positive and 0/2 progress-then-stop outcomes.
Contrast groups require both the positive and alternate/refusal variant to
be correct where two such cases are supplied.

Latency: warm host model-call wall time, including prompt rendering,
synchronized prefill and greedy diagnostic. Serial single sweep; excludes
cold startup, Android, UI dispatch and speech; no Skydive or phone speed
claim. After inspection, treat fixture as regression rather than blind.
