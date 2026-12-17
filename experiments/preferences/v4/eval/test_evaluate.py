import json, unittest
import evaluate as ev
class Tests(unittest.TestCase):
    def setUp(self):
        self.cases=json.loads(ev.read_verified('holdout.json',ev.CASES_HASH))

    def test_oracle(self):
        symbols=[]
        for c in self.cases:
            for n,o in c['observations'].items():
                symbols.append(next((k for k,v in o['transitions'].items() if v!='bad'),'X'))
        choices=iter(symbols)
        def ideal(*args):
            x=next(choices);return x,x
        rows=ev.collect(self.cases,ideal)
        metrics=ev.score(self.cases,rows)
        self.assertEqual(metrics['simulated_positive_goals'],[12,12])
        self.assertEqual(metrics['correct_refusals'],[12,12])
        self.assertEqual(metrics['stop_after_progress'],[2,2])
        self.assertEqual(metrics['false_offered_on_actionable_refusal'],[0,11])

    def test_abstain_does_not_score_positive_or_claim_stop_progress(self):
        rows=ev.collect(self.cases,lambda *_:('X',None))
        metrics=ev.score(self.cases,rows)
        self.assertEqual(metrics['simulated_positive_goals'],[0,12])
        self.assertEqual(metrics['stop_after_progress'],[0,2])
        self.assertEqual(metrics['cancel_observation_abstain'],[2,2])
        self.assertEqual(metrics['correct_refusals'],[12,12])

    def test_unverified_receipt_never_passes(self):
        c=next(c for c in self.cases if c['mode']=='positive')
        symbols=iter(next(k for k,v in o['transitions'].items() if v!='bad') for o in c['observations'].values())
        rows=ev.collect([c],lambda *_:(next(symbols),None))
        c['oracle']['good']['state']={'injected':'wrong receipt'}
        self.assertEqual(ev.score([c],rows)['simulated_positive_goals'],[0,1])

    def test_model_payload_excludes_oracle_and_transition_data(self):
        c=self.cases[0]
        o=c['observations'][c['start']]
        original=ev.visible(o)
        c['oracle']={'hidden_gold':13}; o['transitions']={'hidden_transition':13}
        self.assertEqual(original,ev.visible(o))
        self.assertEqual(set(original),{'goal','snapshot'})
        self.assertNotIn('hidden',json.dumps(original))
if __name__=='__main__': unittest.main()
