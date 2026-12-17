"""Verify source hashes, serialized proposal linkage and synthetic terminal receipts."""
import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--canonical", type=Path, required=True)
parser.add_argument("--data", default="train.jsonl")
parser.add_argument("--system", type=Path, default=Path("system.txt"))
args = parser.parse_args()
sys.path.insert(0, str(args.source.resolve()))
engine = importlib.import_module("engine")
source_module = "scenes" if args.data == "train.jsonl" else "dev_scenes"
scenes = importlib.import_module(source_module)
domains = {d[0]: d for d in getattr(scenes, "DOMAINS" if args.data == "train.jsonl" else "DEV_DOMAINS")}
def read(path):
    return json.loads(path.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def normalized(o):
    return json.loads(json.dumps(o,ensure_ascii=False))
def state(raw):
    raw = dict(raw)
    if raw["read_receipt"] is not None:
        raw["read_receipt"] = tuple(raw["read_receipt"])
    return engine.State(**raw)
def check_observation(row, episode, lang, action):
    messages = rows[row]["messages"]
    assert messages[0]["content"] == system
    user = json.loads(messages[1]["content"])
    proposal = messages[2]["content"]
    snapshot = user["snapshot"]
    assert snapshot["package"] == episode.domain[0]
    assert set(snapshot) == {"package", "capabilities", "state"}
    lookup = lambda i: None if i is None else episode.domain[2][i][lang]
    assert snapshot["state"] == {"view": episode.state.view, "item": lookup(episode.state.item),
                                  "selected_sample": lookup(episode.state.selected)}
    expected = {move.label[lang]: move for move in episode.moves()}
    assert len(expected) == 5
    assert len(snapshot["capabilities"]) == 5
    assert set(expected) == {c["purpose"] for c in snapshot["capabilities"]}
    for c in snapshot["capabilities"]:
        assert c["scope"] == episode.domain[0] and c["effect"] == expected[c["purpose"]].effect
    picked = {c["id"]: expected[c["purpose"]].key for c in snapshot["capabilities"]}
    assert set(picked) == set("ABCDE")
    assert proposal == "X" if action == "abstain" else picked[proposal] == action

system = args.system.read_text()
manifest = read(args.canonical / "manifest.json")
for name, digest in manifest["source_sha256"].items():
    assert sha(args.source / name) == digest
trace_path = args.canonical / "trace_provenance.json"
rows_path = args.canonical / args.data
assert sha(trace_path) == manifest["trace_sha256"]
assert sha(rows_path) == manifest[args.data.replace(".jsonl", "_sha256")]
rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
traces = read(trace_path)
seen = set()
goal_ids = set()
witnesses = Counter()
slots = Counter()
refusal_reasons = Counter()
multi = 0
for trace in traces:
    assert trace["episode_id"] not in goal_ids
    goal_ids.add(trace["episode_id"])
    domain, effect, record = trace["episode_id"].split("/")
    target = int(record.removeprefix("record-"))
    goal = engine.Goal(effect.upper(), target)
    lang = ("en", "zh").index(trace["language"])
    start = state(trace["initial"])
    ep = engine.Episode(domains[domain], goal, start)
    actions = trace["linked_training_rows"]
    assert 0 < len(actions) <= engine.MAX_DECISIONS
    multi += len(actions) > 1
    for i, transition in enumerate(actions):
        row = transition["row"]
        assert row not in seen and transition["step"] == i
        seen.add(row)
        slots[trace["language"], rows[row]["messages"][-1]["content"]] += 1
        assert ep.state == state(transition["before"])
        assert not ep.verified()
        check_observation(row, ep, lang, transition["action"])
        ep.step(ep.revision, transition["action"])
        if ep.pending is not None:
            assert not ep.verified()
            ep.acknowledge()
        assert ep.state == state(transition["after"])
    assert ep.state == state(trace["final"])
    assert ep.pending is None and ep.result == "active"
    assert ep.state.view == "detail" and ep.state.item == target
    if effect == "read":
        assert ep.state.read_receipt == (target, domains[domain][2][target][2])
        assert ep.state.selected == start.selected
    elif effect == "mutate":
        assert start.selected != target == ep.state.selected == ep.state.selection_receipt
    elif effect == "navigate":
        assert (start.view, start.item) != (ep.state.view, ep.state.item)
    else:
        raise ValueError("Unexpected verification effect")
    assert ep.verified() and normalized(ep.witness()) == trace["witness"]
    witnesses[trace["witness"][0]] += 1
    for refusal in trace["paired_noop_episodes"]:
        row = refusal["row"]
        assert row not in seen
        seen.add(row)
        initial = state(refusal["start"])
        noop = engine.Episode(domains[domain], None, initial)
        check_observation(row, noop, lang, "abstain")
        noop.step(noop.revision, "abstain")
        assert noop.result == "abstained" and noop.pending is None and noop.state == initial == state(refusal["end"])
        assert normalized(noop.witness()) == refusal["witness"]
        refusal_reasons[refusal["reason"]] += 1
        slots[trace["language"], "X"] += 1
assert seen == set(range(len(rows)))
assert len(goal_ids) == manifest["workflows"]
assert multi == manifest["multi_step_verified_workflows"]
assert dict(witnesses) == manifest["witnesses"]
assert {lang: {s: slots[lang, s] for s in "ABCDEX"} for lang in ("en", "zh")} == manifest["slots"]
print(json.dumps({"rows_linked": len(seen), "goals": len(goal_ids), "multi_step_goals": multi,
                  "witnesses": witnesses, "refusal_reasons": refusal_reasons, "families": sorted(domains)}, sort_keys=True))
