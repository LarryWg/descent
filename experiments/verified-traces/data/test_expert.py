import hashlib
import json
import unittest
from collections import Counter

from engine import Episode, Goal, State
from generate import generate
from scenes import DOMAINS


class ExpertTests(unittest.TestCase):
    def test_wrong_record_denied_even_with_valid_control(self):
        env = Episode(DOMAINS[0], Goal("NAVIGATE",0), State("index"))
        self.assertTrue(any(m.key=="detail-1" for m in env.moves()))
        env.step(env.revision,"detail-1")
        self.assertEqual(env.result,"rejected")
        self.assertFalse(env.verified())
        self.assertEqual(env.state,env.initial)

    def test_read_no_receipt_no_success(self):
        env = Episode(DOMAINS[0],Goal("READ",0),State("detail",0,1))
        env.step(env.revision,"read")
        self.assertFalse(env.verified())
        self.assertIsNone(env.state.read_receipt)
        env.acknowledge()
        self.assertEqual(env.witness(),("read_receipt",(0,"sample mass: 12 g")))
        self.assertEqual(env.state.selected,1)

    def test_selection_no_tick_and_trusted_stop(self):
        env = Episode(DOMAINS[0],Goal("MUTATE",0),State("detail",0,1))
        env.step(env.revision,"select")
        self.assertEqual(env.state.selected,1)
        self.assertFalse(env.verified())
        env.stop()
        env.acknowledge()
        self.assertEqual(env.result,"stopped")
        self.assertFalse(env.verified())
        self.assertEqual(env.state.selected,1)

    def test_noop_disallows_even_valid_offered_actions(self):
        initial = State("detail",0,0)
        pair = Episode(DOMAINS[0],None,initial)
        pair.step(pair.revision,"abstain")
        self.assertEqual(pair.witness(),("unchanged",True))
        wrong = Episode(DOMAINS[0],None,initial)
        wrong.step(wrong.revision,"select")
        self.assertEqual(wrong.result,"rejected")
        self.assertEqual(wrong.state,initial)
        self.assertFalse(wrong.verified())

    def test_stale_structural_choice_is_never_authority(self):
        env = Episode(DOMAINS[0],Goal("NAVIGATE",0),State("home"))
        known=env.revision
        env.step(known,"catalog")
        self.assertEqual(env.state.view,"catalog")
        env.step(known,"index")
        self.assertEqual(env.result,"rejected")
        self.assertEqual(env.state.view,"catalog")

    def test_dev_uses_disjoint_domains_and_has_its_own_goals(self):
        from dev_scenes import DEV_DOMAINS
        self.assertFalse({x[0] for x in DOMAINS} & {x[0] for x in DEV_DOMAINS})
        tr, _, _ = generate()
        dv, _, report = generate(DEV_DOMAINS)
        payload = lambda data: {json.loads(line)["messages"][1]["content"] for line in data.splitlines()}
        self.assertFalse(payload(tr) & payload(dv))
        self.assertEqual(report["workflows"],18)
        self.assertEqual(report["act_rows"],report["abstain_rows"])
        self.assertEqual({json.loads(line)["messages"][0]["content"] for line in tr.splitlines()},
                         {json.loads(line)["messages"][0]["content"] for line in dv.splitlines()})

    def test_witnesses_do_not_leak_and_act_abstain_are_balanced(self):
        arr, audit, index = generate()
        rows=[json.loads(line)["messages"] for line in arr.splitlines()]
        traces=json.loads(audit)
        self.assertEqual(len(rows),270)
        self.assertEqual(len({t["episode_id"] for t in traces}),54)
        counts=Counter(r[-1]["content"] for r in rows)
        self.assertEqual(counts["X"],135)
        self.assertEqual([counts[c] for c in "ABCDE"],[27]*5)
        acts=[a["row"] for t in traces for a in t["linked_training_rows"]]
        noops=[a["row"] for t in traces for a in t["paired_noop_episodes"]]
        self.assertEqual(sorted(acts+noops),list(range(270)))
        for row in rows:
            request = json.loads(row[1]["content"])
            self.assertEqual(set(request),{"snapshot","goal"})
            self.assertEqual(set(request["snapshot"]["state"]),{"view","item","selected_sample"})
            self.assertEqual(len(request["snapshot"]["capabilities"]),5)
        self.assertEqual(index["train_sha256"],hashlib.sha256(arr).hexdigest())
        self.assertEqual(generate(),(arr,audit,index))


if __name__ == "__main__":
    unittest.main()
