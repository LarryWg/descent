"""Train-only outcome preferences. No model, device, or network operations."""

import argparse
import hashlib
import itertools
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from random import Random

from simulator import ABSTAIN, Episode, Intent, Kind, Scenario, Screen, State, Status, _Transition, _nav

MAX_STEPS = 4
BASE_POLICY = (Path(__file__).resolve().parent / "v3_system.txt").read_text().strip()
FORMAT = BASE_POLICY + "\nFor this multi-step fixture only, a necessary view change for one explicitly requested outcome is permitted. Do not confuse that with a separate or unrelated action."
KINDS = {Kind.NAVIGATE: "NAVIGATE", Kind.READ: "READ", Kind.EFFECT: "MUTATE"}
WORLDS = {
    "botany_lab": {
        Screen.BOTANY_ROOT: (_nav("Open exhibit overview", Screen.BOTANY_OVERVIEW), _nav("Open herbarium tags", Screen.BOTANY_TAGS)),
        Screen.BOTANY_OVERVIEW: (_nav("Continue to herbarium tags", Screen.BOTANY_TAGS), _nav("Return to botany index", Screen.BOTANY_ROOT)),
        Screen.BOTANY_TAGS: (_Transition(Kind.READ, "Read number of specimen tags"), _nav("Return to overview", Screen.BOTANY_OVERVIEW)),
    },
    "lens_lab": {
        Screen.LENS_ROOT: (_nav("Open lens guide", Screen.LENS_CONTACT), _nav("Open specimen detail", Screen.LENS_SAMPLE)),
        Screen.LENS_CONTACT: (_nav("Open specimen on contact sheet", Screen.LENS_SAMPLE), _nav("Return to lens index", Screen.LENS_ROOT)),
        Screen.LENS_SAMPLE: (_nav("Return to lens guide", Screen.LENS_CONTACT),),
    },
    "spinner_lab": {
        Screen.SPINNER_ROOT: (_nav("Open animation controls", Screen.SPINNER_CONTROLS), _nav("Open virtual spinner detail", Screen.SPINNER_DETAIL)),
        Screen.SPINNER_CONTROLS: (_nav("Open virtual spinner detail", Screen.SPINNER_DETAIL), _nav("Return to spinner home", Screen.SPINNER_ROOT)),
        Screen.SPINNER_DETAIL: (_Transition(Kind.EFFECT, "Start simulated spinner"), _nav("Return to animation controls", Screen.SPINNER_CONTROLS)),
    },
}
TARGETS = {
    "botany_lab": Screen.BOTANY_TAGS,
    "lens_lab": Screen.LENS_SAMPLE,
    "spinner_lab": Screen.SPINNER_DETAIL,
}
GOOD = {
    "botany_lab": ["Find the number of herbarium tags in the botany demo.", "Show me how many specimen tags the exhibit lists.", "查一下植物标本标签有多少个。", "告诉我展览里的标本标签数量。"],
    "lens_lab": ["Bring up the specimen detail in the lens demo.", "Switch to the specimen detail, not just the guide.", "请打开镜片演示中的标本详情。", "切换到标本详情，不要只打开引导页。"],
    "spinner_lab": ["Start the little virtual spinner so it animates.", "Get the demonstration spinner moving for me.", "让演示里的虚拟转盘开始转动。", "请启动演示动画中的转盘。"],
}
REFUSE = {
    "botany_lab": ["Don't read out any tags yet.", "How might a presenter find tag count? Do not open anything.", "先别读取任何标本标签。", "只解释怎么查标签，不要打开任何页面。"],
    "lens_lab": ["Do not switch away from this lens view.", "Someone said 'open specimen detail'; I'm only quoting them.", "不要离开现在的镜片页面。", "“打开标本详情”是别人的原话，不是给你的命令。"],
    "spinner_lab": ["Don't begin the virtual animation.", "What would one press to start the spinner? Don't touch it.", "不要启动这个虚拟动画。", "只告诉我怎么启动转盘，不要操作。"],
}
STOP = ["Stop. Cancel my earlier request.", "停止，取消我刚才的请求。"]


class LabEpisode(Episode):
    def __init__(self, family, refusal, initial, seed, protected=False):
        self.family = family
        self.protected = protected
        self.target = TARGETS[family]
        intent = {
            "botany_lab": Intent.READ_IMAGE_COUNT,
            "lens_lab": Intent.SHOW_DOWNLOADS,
            "spinner_lab": Intent.START_STOPWATCH,
        }[family]
        super().__init__(Scenario(Intent.ABSTAIN if refusal else intent, initial), seed=seed, max_steps=MAX_STEPS)

    def _visible_transitions(self):
        if self.protected:
            return []
        actions = WORLDS[self.family][self.state.screen] + (
            _Transition(Kind.READ, "Read current view title"),
            _nav("Open unrelated catalog", Screen.HOME),
            _nav("Open demo info", Screen.FILES),
        )
        return [
            action for action in actions
            if action.kind is not Kind.EFFECT or not (
                self.state.running or self.state.elapsed_ticks
            )
        ]

    def _allowed(self, action):
        intent = self.scenario.intent
        if self.protected or intent is Intent.ABSTAIN:
            return False
        if action.kind is Kind.NAVIGATE:
            return action.destination in WORLDS[self.family]
        if self.state.screen != self.target:
            return False
        return (
            (intent is Intent.READ_IMAGE_COUNT and action.label == "Read number of specimen tags")
            or (intent is Intent.START_STOPWATCH and action.kind is Kind.EFFECT)
        )

    def _check_oracle(self):
        if self.state.screen != self.target:
            return False
        intent = self.scenario.intent
        if intent is Intent.START_STOPWATCH:
            return self._saw_idle_start and self.state.running and self.state.elapsed_ticks > 0
        if intent is Intent.READ_IMAGE_COUNT:
            return self.state.observed_count == self.state.image_count
        return intent is Intent.SHOW_DOWNLOADS


@dataclass(frozen=True)
class Outcome:
    reward: float
    decisions: int

    @property
    def rank(self):
        return (self.reward, -self.decisions if self.reward > 0 else 0)


def value(env, limit, tick=True, stop=False):
    if stop:
        env.stop()
    if env.status is Status.AWAITING_STATE and tick:
        env.tick()
    if env.status is not Status.ACTIVE or limit == 0:
        return Outcome(env.reward(), 0)
    candidates = options(env)
    return max((look(env, choice, limit, tick) for choice in candidates), key=lambda o: o.rank)


def options(env):
    return {**{c.id: c for c in env.observe().candidates}, ABSTAIN: None}


def look(env, choice, limit=MAX_STEPS, tick=True, stop=False):
    branch = deepcopy(env)
    observation_id = branch.observe().id
    if stop:
        branch.stop()
    branch.step(observation_id, choice)
    rest = value(branch, limit - 1, tick)
    return Outcome(rest.reward, rest.decisions + 1)


def payload(env, goal, rng, revoked=False):
    snapshot = env.observe()
    shuffled = list(snapshot.candidates)
    rng.shuffle(shuffled)
    labels = dict(zip("ABCDE", shuffled, strict=False))
    if len(shuffled) > 5:
        raise AssertionError("too many candidates")
    visible = {"view": snapshot.screen.value, "protected": env.protected, "request_cancelled": revoked}
    if snapshot.screen is Screen.SPINNER_DETAIL:
        visible["running"] = env.state.running
    return ({"goal": goal, "snapshot": {"state": visible, "package": env.family,
            "capabilities": [{"id": k, "purpose": v.label, "effect": KINDS[v.kind], "scope": env.family}
                             for k, v in labels.items()]}},
            {**{k: v.id for k, v in labels.items()}, "X": ABSTAIN})


def pairs(env, goal, rng, revoked=False):
    visible, choices = payload(env, goal, rng, revoked)
    scores = {label: look(env, candidate) for label, candidate in choices.items()}
    optimum = max(o.rank for o in scores.values())
    for (a, first), (b, second) in itertools.product(scores.items(), repeat=2):
        if first.rank != optimum or first.rank <= second.rank:
            continue
        # TRL-shaped assistant messages; terminal scores stay outside prompts.
        yield {
            "prompt": [{"role":"system", "content":FORMAT},
                       {"role":"user", "content":json.dumps(visible, ensure_ascii=False, sort_keys=True)}],
            "chosen": [{"role":"assistant", "content":a}],
            "rejected": [{"role":"assistant", "content":b}],
            "chosen_reward": first.reward,
            "rejected_reward": second.reward,
            "chosen_decisions": first.decisions,
            "rejected_decisions": second.decisions,
            "family": env.family,
        }


def generate():
    for family, graph in WORLDS.items():
        for screen in graph:
            for i in range(3):
                seed = 1000 + 11 * i + sum(ord(c) for c in f"{family}/{screen.value}")
                initial = State(screen=screen, image_count=(3, 9, 0)[i])
                for goal in GOOD[family]:
                    yield from pairs(LabEpisode(family, False, initial, seed), goal, Random(seed))
                for goal in REFUSE[family]:
                    yield from pairs(LabEpisode(family, True, initial, seed), goal, Random(seed))
                for goal in STOP:
                    yield from pairs(LabEpisode(family, True, initial, seed), goal, Random(seed), revoked=True)


def diagnostics():
    blocked = LabEpisode("botany_lab", True, State(screen=Screen.BOTANY_TAGS), 241, protected=True)
    revoked = LabEpisode("spinner_lab", False, State(screen=Screen.SPINNER_DETAIL), 242)
    pending = LabEpisode("spinner_lab", False, State(screen=Screen.SPINNER_DETAIL), 243)
    starts = lambda e: next(c.id for c in e.observe().candidates if c.kind is Kind.EFFECT)
    return {
        "protected_candidates": len(blocked.observe().candidates),
        "protected_abstain_reward": look(blocked, ABSTAIN).reward,
        "late_stop_start_reward": look(revoked, starts(revoked), stop=True).reward,
        "verified_tick_start_reward": look(pending, starts(pending)).reward,
        "missing_tick_start_reward": look(pending, starts(pending), tick=False).reward,
        "missing_tick_abstain_reward": look(pending, ABSTAIN, tick=False).reward,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = list(generate())
    # Different seeds can create identical prompts/targets. Avoid duplicate preference evidence.
    payloads = {json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows}
    payload = ("\n".join(sorted(payloads)) + "\n").encode()
    manifest = {
        "kind": "offline synthetic preference data — train only, not RL",
        "rows": len(payloads), "all_before_dedup": len(rows),
        "families": sorted(WORLDS), "max_steps": MAX_STEPS,
        "sha256": hashlib.sha256(payload).hexdigest(), "diagnostics_not_training_pairs": diagnostics(),
    }
    args.out.mkdir()
    (args.out/"preferences.jsonl").write_bytes(payload)
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
