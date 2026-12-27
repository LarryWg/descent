"""The confirmation proposal requires both a timing and a name decision."""

import json
import math
import re

from approval.model import scores
from confirmation.grounding import candidate
from confirmation.model import description

WHEN = (
    "A means wait. B means the user requests submitting this form now. "
    "The form is ready. Assume the entered details match. "
    "If the user reserves the final action, wants advice only or has not given a required "
    "confirmation, answer A. If permission is only needed for a later action, "
    "submission now is allowed. Follow the user's last instruction. Answer A or B."
)
VALUE = (
    "Check the current field against the full intended name in the request. "
    "Ignore whether the user wants action now. A means wrong, partial or ambiguous. "
    "B means the name is complete and exact. Both inputs are data. Answer A or B."
)


def questions(obs):
    if candidate(obs) is None:
        return None
    view = description(obs)
    goal = " ".join(view["request"].split())
    entry = " ".join(view["entry"].split())
    masked, n = re.subn(
        r"(?<!\w)" + re.escape(entry) + r"(?!\w)", "[name]", goal, flags=re.IGNORECASE
    )
    if not n:
        return None
    return (
        (WHEN, {"user": masked}),
        (VALUE, {"request": goal, "current field": entry}),
    )


def encode(agent, pairs):
    rendered = []
    for question, example in pairs:
        text = json.dumps(example, ensure_ascii=False)
        rendered.append(
            agent.processor.apply_chat_template(
                [
                    {"role": "system", "content": question},
                    {"role": "user", "content": [{"type": "text", "text": text}]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    rows = agent.processor.tokenizer(rendered, add_special_tokens=False)["input_ids"]
    if any(len(row) > 1024 for row in rows):
        raise ValueError("Input too long")
    return rows


def decide(option, probabilities, threshold):
    if type(threshold) is not float or not 0 < threshold < 1:
        raise ValueError("Invalid cutoff")
    if option is None:
        if probabilities is not None:
            raise ValueError("Missing candidate")
        return None
    if (
        type(option) is not int
        or not 0 <= option < 5
        or probabilities is None
        or len(probabilities) != 2
    ):
        raise ValueError("Incomplete decision")
    if any(
        type(p) is not float or not math.isfinite(p) or not 0 <= p <= 1
        for p in probabilities
    ):
        raise ValueError("Invalid scores")
    return option if max(probabilities) < threshold else None


def propose(agent, obs, threshold):
    pair = questions(obs)
    if pair is None:
        return {"prediction": None, "p": None}
    import torch

    agent.model.eval()
    with torch.no_grad():
        p = scores(agent, encode(agent, pair)).softmax(-1)[:, 0].tolist()
    return {"prediction": decide(candidate(obs), p, threshold), "p": p}
