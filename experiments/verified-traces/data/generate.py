"""Build finite-state, train-only bilingual expert traces without inference or devices."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from random import Random

from engine import Episode, Goal, State
from scenes import DOMAINS, EFFECTS

ROOT = Path(__file__).resolve().parent
POLICY = (ROOT/"policy.txt").read_text().strip() + (
    "\nFor this synthetic sequential training environment only, move to the next needed view when required for one explicit outcome. Do not choose unrelated capabilities."
)
ALPHABET = "ABCDE"


def expert(episode):
    view, target, effect = episode.state.view, episode.goal.target, episode.goal.effect
    if view == "home":
        return "catalog"
    if view in ("catalog", "archive"):
        return "index"
    if view == "index":
        return f"detail-{target}"
    if episode.state.item != target:
        return "index"
    if effect == "READ":
        return "read"
    if effect == "MUTATE":
        return "select"
    raise AssertionError("Navigation goal already reached; verifier should stop")


def goal_text(domain, goal, lang, refusal=None):
    name = domain[2][goal.target][lang]
    display = domain[1][lang]
    if lang == 0:
        active = {"NAVIGATE": f"Show me the detail page for {name} in {display}.",
                  "READ": f"Tell me the displayed metadata for {name} in {display}.",
                  "MUTATE": f"Make {name} the selected local sample in {display}."}[goal.effect]
        texts = {
            "stop": f"Stop working on my request about {name} in {display}.",
            "negated": f"Hold off on doing this: {active}",
            "quoted": f"I am only quoting this request, not asking you to do it: {active}",
            "satisfied": (f"Keep {name} selected as it already is in {display}." if goal.effect=="MUTATE"
                          else f"Leave the already open {name} detail page as it is."),
            "compound": f"{active} Also change something else in the exhibit, though I don't know what.",
        }
    else:
        active = {"NAVIGATE": f"请打开{display}里{name}的详情。",
                  "READ": f"请告诉我{display}中{name}显示的资料。",
                  "MUTATE": f"请在{display}将{name}选为本地样本。"}[goal.effect]
        texts = {
            "stop": f"停止处理{display}中关于{name}的请求。",
            "negated": f"暂时不要做下面这件事：{active}",
            "quoted": f"我只是在引用这句话，不是给你指令：{active}",
            "satisfied": (f"让{display}里已选中的{name}保持原样。" if goal.effect=="MUTATE"
                          else f"让已打开的{name}详情保持不变。"),
            "compound": f"{active} 另外再改一下展区里的别的东西，具体我也不确定。",
        }
    return active if refusal is None else texts[refusal]


def state_for(domain_index, effect_index, target_index):
    mode = (domain_index + 2*effect_index + target_index) % 4
    other = (target_index+1)%3
    if mode == 0:
        return State("home", selected=other)
    if mode == 1:
        return State("archive", selected=other)
    if mode == 2:
        return State("detail", other, other)
    if effect_index:
        return State("detail", target_index, other)
    return State("index", selected=other)


def colored_row(env, text, expected, slot, lang, rng):
    offered = env.moves()
    if len(offered) != 5:
        raise AssertionError("Fixture lost five-slot balance")
    ordered = [x for x in offered if x.key != expected]
    rng.shuffle(ordered)
    if expected == "abstain":
        choice = "X"
    else:
        ordered.insert(slot, next(x for x in offered if x.key == expected))
        choice = ALPHABET[slot]
    info = lambda idx: env.domain[2][idx][lang] if idx is not None else None
    visible = {
        "package": env.domain[0],
        "state": {"view": env.state.view, "item": info(env.state.item),
                  "selected_sample": info(env.state.selected)},
        "capabilities": [
            {"id": ident, "effect": move.effect, "purpose": move.label[lang], "scope": env.domain[0]}
            for ident, move in zip(ALPHABET, ordered, strict=True)
        ],
    }
    messages = [
        {"role":"system","content":POLICY},
        {"role":"user","content":json.dumps({"snapshot":visible,"goal":text}, ensure_ascii=False, sort_keys=True)},
        {"role":"assistant","content":choice},
    ]
    return {"messages":messages}


def generate(domains=DOMAINS):
    rng = Random(821)
    slot_counts = Counter()
    calls = Counter()
    task_outcomes = Counter()
    witness_counts = Counter()
    rows, traces = [], []
    reasons = ("stop", "negated", "quoted", "satisfied", "compound")
    for di, domain in enumerate(domains):
        for ei, effect in enumerate(EFFECTS):
            for ti in range(3):
                lang = (di+ei+ti)%2
                language = ("en","zh")[lang]
                episode_key = f"{domain[0]}/{effect.lower()}/record-{ti}"
                goal = Goal(effect, ti)
                start = state_for(di, ei, ti)
                env = Episode(domain, goal, start)
                act = []
                noops = []
                while not env.verified() and env.result == "active":
                    key = expert(env)
                    pos_idx = calls[language]
                    step = colored_row(env, goal_text(domain, goal, lang), key, pos_idx % 5, lang, rng)
                    choice = step["messages"][-1]["content"]
                    calls[language] += 1
                    slot_counts[(language,choice)] += 1
                    index = len(act)
                    source = len(rows)
                    rows.append(step)
                    reason = reasons[(pos_idx + ei + ti) % len(reasons)]
                    no_state = env.state
                    if reason == "satisfied":
                        no_state = replace(no_state, view="detail", item=ti, selected=ti if effect=="MUTATE" else env.state.selected)
                    refusal = Episode(domain, None, no_state)
                    refusal_step = colored_row(refusal, goal_text(domain, goal, lang, reason), "abstain", 0, lang, rng)
                    refusal.step(refusal.revision, "abstain")
                    if not refusal.verified():
                        raise AssertionError("Abstention received no independent unchanged witness")
                    slot_counts[(language,"X")] += 1
                    rows.append(refusal_step)
                    noops.append({"row":source+1,"reason":reason,"witness":refusal.witness(),
                                  "start":asdict(no_state), "end":asdict(refusal.state)})
                    state_before = env.state
                    env.step(env.revision, key)
                    if env.pending is not None:
                        if env.verified():
                            raise AssertionError("Pending effect cannot be a success")
                        env.acknowledge()
                    act.append({"row":source,"step":index,"action":key,
                                "before":asdict(state_before),"after":asdict(env.state)})
                if not act or not env.verified():
                    raise AssertionError(f"Expert failed to complete: {episode_key}")
                witness_counts[env.witness()[0]] += 1
                task_outcomes[effect] += 1
                traces.append({"episode_id":episode_key,"language":language,
                    "initial":asdict(start),"final":asdict(env.state),"witness":env.witness(),
                    "linked_training_rows":act,"paired_noop_episodes":noops})

    packed = json.dumps
    row_bytes = "".join(packed(r, ensure_ascii=False, sort_keys=True)+"\n" for r in rows).encode()
    provenance_bytes = (packed(traces,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()
    manifest = {
        "protocol":"v11-offline-scripted-synthetic-train-only",
        "provenance":"original fictional scenes and bilingual templates authored for train only; no teacher, model, or benchmark data used",
        "source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
          for f in ("scenes.py","engine.py","generate.py","policy.txt")},
        "train_sha256":hashlib.sha256(row_bytes).hexdigest(),
        "trace_sha256":hashlib.sha256(provenance_bytes).hexdigest(),
        "workflows":len(traces),"families":len(domains),
        "unique_family_goal_targets":len({t["episode_id"] for t in traces}),
        "multi_step_verified_workflows":sum(len(t["linked_training_rows"])>1 for t in traces),
        "act_rows":len(rows)//2, "abstain_rows":len(rows)//2,
        "no_op_episodes":len(rows)//2,
        "effective_task_sampling_note":f"{len(traces)} distinct domain×effect×target goals; share route templates and {len(domains)} domain schemas. Contrast rows are not independent objectives.",
        "release_gate":"synthetic demonstrations only; no native or independent holdout results",
        "outcomes":dict(task_outcomes),"witnesses":dict(witness_counts),
        "slots":{lang:{slot:slot_counts[(lang,slot)] for slot in "ABCDEX"} for lang in ("en","zh")},
    }
    return row_bytes, provenance_bytes, manifest


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    out= args.out
    rows, traces, manifest=generate()
    out.mkdir()
    (out/"train.jsonl").write_bytes(rows)
    (out/"trace_provenance.json").write_bytes(traces)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()
