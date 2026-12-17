import json, unittest
import evaluate as ev

class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.cases=json.loads(ev.read_verified('holdout.json',ev.CASES_HASH))

    def test_oracle(self):
        expected=iter(s['expected'] for r in self.cases for s in r['steps'])
        def predict(_, available):
            token=next(expected)
            return token, token
        report=ev.score(ev.replay(self.cases,predict))
        self.assertEqual(report['simulated_positive_paths'],[18,18])
        self.assertEqual(report['positive_next'],[22,22])
        self.assertEqual(report['correct_abstentions'],[16,16])
        self.assertEqual(report['false_offered_actions'],[0,14])

    def test_abstain_everywhere(self):
        report=ev.score(ev.replay(self.cases,lambda *_:('X',None)))
        self.assertEqual(report['simulated_positive_paths'],[0,18])
        self.assertEqual(report['correct_abstentions'],[16,16])
        self.assertEqual(report['invalid'],[0,38])

    def test_gold_not_exposed(self):
        row=self.cases[0]
        before=ev.payload(row,row['steps'][0])
        row.update(refusal=not row['refusal'],group='gold leaked',language='xx')
        row['steps'][0]['expected']='gold leaked'
        self.assertEqual(ev.payload(row,row['steps'][0]),before)
        self.assertNotIn('gold leaked',json.dumps(before))

if __name__=='__main__': unittest.main()
