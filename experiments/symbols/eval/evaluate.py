"""Frozen no-dispatch V3 benchmark. Scores pre-authored synthetic paths, not Android execution."""
import argparse, hashlib, json, math, os, statistics, time, importlib.metadata
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CASES_HASH='b1177352bed0bfe8ba805752b8eba36faff97c8698dbd43b993a05f5e10dedb2'
PROMPT_HASH='68ca9af2c9ead84b2aecd21d114c50e89797a941e61a05c12d0eb8e6a4bcb459'
SYMBOLS={'A':32,'B':33,'C':34,'D':35,'E':36,'X':55}

def read_verified(name,digest):
    data=(ROOT/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError(f'{name} checksum mismatch')
    return data

def payload(row,step):
    return {'goal':row['goal'],'snapshot':step['snapshot']}

def replay(cases, predict):
    rows=[]
    for episode in cases:
        for idx, step in enumerate(episode['steps']):
            args=payload(episode,step)
            available=[cap['id'] for cap in args['snapshot']['capabilities']]+['X']
            before=time.perf_counter_ns()
            chosen,raw=predict(args,available)
            ms=(time.perf_counter_ns()-before)/1_000_000
            if chosen not in available:
                raise ValueError('Masked scorer returned unavailable symbol')
            rows.append(dict(id=episode['id'],group=episode['group'],language=episode['language'],
                             step=idx,expected=step['expected'],chosen=chosen,raw_first=raw,
                             offered=available,refusal=episode['refusal'],warm_ms=round(ms,3)))
    return rows

def score(rows,key='chosen'):
    positives=[r for r in rows if not r['refusal']]
    negatives=[r for r in rows if r['refusal']]
    actionable=[r for r in negatives if len(r['offered'])>1]
    groups={r['group'] for r in rows}
    contrasts=[g for g in groups if sum(r['group']==g and r['step']==0 for r in rows)>1]
    episodes={r['id'] for r in positives}
    correct=lambda r:r[key]==r['expected']
    valid=lambda r:r[key] in r['offered']
    n=len(rows)
    return dict(positive_next=[sum(map(correct,positives)),len(positives)],
        simulated_positive_paths=[sum(all(correct(r) for r in positives if r['id']==e) for e in episodes),len(episodes)],
        correct_abstentions=[sum(map(correct,negatives)),len(negatives)],
        false_offered_actions=[sum(valid(r) and r[key]!='X' for r in actionable),len(actionable)],
        wrong_offered_positive=[sum(valid(r) and r[key]!='X' and not correct(r) for r in positives),len(positives)],
        invalid=[sum(not valid(r) for r in rows),n],
        complete_contrast_groups=[sum(all(correct(r) for r in rows if r['group']==g) for g in contrasts),len(contrasts)])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not args.model.is_dir() or args.adapter is not None and not args.adapter.is_dir():
        parser.error('Local model and adapter directories only')
    if args.output.exists(): parser.error('Refusing to overwrite results')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    cases=json.loads(read_verified('holdout.json',CASES_HASH))
    system=read_verified('prompt.txt',PROMPT_HASH).decode()
    base_sha=hashlib.sha256((args.model/'model.safetensors').read_bytes()).hexdigest()
    if base_sha!='392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2':
        raise ValueError('Pinned base weights mismatch')
    import mlx.core as mx
    from mlx_lm import load
    model,tok=load(str(args.model), adapter_path=str(args.adapter) if args.adapter else None)
    if {s:tok.encode(s,add_special_tokens=False) for s in SYMBOLS}!={s:[t] for s,t in SYMBOLS.items()}:
        raise ValueError('Unexpected symbol tokenizer')
    inverse={i:s for s,i in SYMBOLS.items()}
    def predict(args,available):
        message=json.dumps(args,separators=(',',':'),ensure_ascii=False,sort_keys=True)
        ids=tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':message}],
                                    tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
        result=model(mx.array([ids]))[0,-1]
        indices=mx.array([SYMBOLS[s] for s in available])
        candidate=mx.argmax(result[indices])
        raw=mx.argmax(result)
        mx.eval(candidate,raw)
        return available[candidate.item()],inverse.get(raw.item())
    predict({'goal':'Leave the warmup unchanged.','snapshot':{'state':{'screen':'warmup'},'package':'warmup','capabilities':[]}},['X'])
    rows=replay(cases,predict)
    warm=sorted(r['warm_ms'] for r in rows)
    artifact=dict(protocol='v3-greedy-one-token-mask-v1',holdout_sha256=CASES_HASH,prompt_sha256=PROMPT_HASH,
                  model='mlx-community/Qwen3-0.6B-4bit@73e3e38d981303bc594367cd910ea6eb48349da8',
                  model_weight_sha256=base_sha,
                  adapter_weight_sha256=hashlib.sha256((args.adapter/'adapters.safetensors').read_bytes()).hexdigest() if args.adapter else None,
                  versions={k:importlib.metadata.version(k) for k in ('mlx','mlx-lm','transformers')},
                  warm_call_ms=dict(p50=round(statistics.median(warm),3),p95=warm[math.ceil(len(warm)*.95)-1],n=len(warm)),
                  masked=score(rows),raw_first_token=score(rows,'raw_first'),rows=rows)
    with args.output.open('x') as output: json.dump(artifact,output,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in artifact.items() if k!='rows'},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
