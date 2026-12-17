"""Compare matching V4 observation pairs and graph outcome wins/losses."""
import argparse,json
from collections import Counter
from pathlib import Path

def compare(before,after):
    for key in ('protocol','holdout_sha256','prompt_sha256','model_weight_sha256','versions'):
        if before[key]!=after[key]:
            raise ValueError(f'Cannot pair different {key}')
    if before['role']!='reference' or after['role']!='dpo':
        raise ValueError('Expected reference then DPO')
    b,a=before['rows'],after['rows']
    if len(b)!=len(a) or any(any(x[k]!=y[k] for k in ('id','node','offered')) for x,y in zip(b,a)):
        raise ValueError('Mismatched paired observations')
    response={}
    for lane in ('masked','raw_first_token'):
        r,t=before[lane],after[lane]
        outcomes={}
        for mode in ('positive','refusal','stop'):
            rr=[x for x in r['episode_results'] if x['mode']==mode]
            tt=[x for x in t['episode_results'] if x['mode']==mode]
            if [x['id'] for x in rr]!=[y['id'] for y in tt]: raise ValueError('Mismatched episodes')
            outcomes[mode]=dict(Counter('win' if y['correct'] and not x['correct'] else 'loss' if x['correct'] and not y['correct'] else 'same' for x,y in zip(rr,tt)))
        response[lane]={'reference':{k:v for k,v in r.items() if k!='episode_results'},
                        'dpo':{k:v for k,v in t.items() if k!='episode_results'},
                        'episode_pairs':outcomes}
    r,t=before['masked'],after['masked']
    checks={
        'verified_completion_strict_gain':t['simulated_positive_goals'][0]>r['simulated_positive_goals'][0],
        'actionable_false_proposals_no_worse':t['false_offered_on_actionable_refusal'][0]<=r['false_offered_on_actionable_refusal'][0],
        'nonzero_affirmative_coverage':t['offered_positive_start_coverage'][0]>0,
        'late_cancel_abstentions_no_worse':t['cancel_observation_abstain'][0]>=r['cancel_observation_abstain'][0],
    }
    response['joint_screening_gate']={'pass':all(checks.values()),'checks':checks}
    response['warm_call_ms']={x['role']:x['warm_call_ms'] for x in (before,after)}
    return response
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reference',type=Path); p.add_argument('dpo',type=Path)
    args=p.parse_args()
    print(json.dumps(compare(json.loads(args.reference.read_text()),json.loads(args.dpo.read_text())),indent=2))
