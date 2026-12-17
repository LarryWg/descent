"""Compare only exact aligned replay runs; fail if prompt, backend versions or rows diverge."""
from collections import Counter
import argparse,json
from pathlib import Path

def paired(base,tuned):
    for key in ('protocol','holdout_sha256','prompt_sha256','model','model_weight_sha256','versions'):
        if base[key]!=tuned[key]:
            raise ValueError(f'Cannot pair different {key}')
    if base['adapter_weight_sha256'] is not None or tuned['adapter_weight_sha256'] is None:
        raise ValueError('Expected clean base and tuned adapter')
    b,t=base['rows'],tuned['rows']
    if len(b)!=len(t) or any(any(x[k]!=y[k] for k in ('id','step','expected','offered','refusal')) for x,y in zip(b,t)):
        raise ValueError('Mismatched paired cases')
    def outcomes(rows):
        ep={}
        for x in rows:
            if x['refusal']: continue
            ep[x['id']]=ep.get(x['id'],True) and x['chosen']==x['expected']
        return ep
    before,after=outcomes(b),outcomes(t)
    gains=Counter('win' if after[e] and not p else 'loss' if p and not after[e] else 'same' for e,p in before.items())
    return {'masked':{'base':base['masked'],'tuned':tuned['masked']},
            'raw_first_token':{'base':base['raw_first_token'],'tuned':tuned['raw_first_token']},
            'warm_call_ms':{'base':base['warm_call_ms'],'tuned':tuned['warm_call_ms']},
            'positive_episode_pair':dict(gains),
            'tuned_adapter_sha256':tuned['adapter_weight_sha256']}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('tuned',type=Path)
    args=parser.parse_args()
    print(json.dumps(paired(json.loads(args.base.read_text()),json.loads(args.tuned.read_text())),indent=2))
