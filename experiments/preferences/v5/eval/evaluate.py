"""Deterministic paired V4 replay with detached state receipts. No device I/O."""
import argparse, hashlib, json, math, os, statistics, time, importlib.metadata
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CASES_HASH='eef6d52b539ec4cae7a7c88823fbf87f832d7f53a398511f5d400f067d4cb5a8'
PROMPT_HASH='839c7b5e6f4553ed11098032a3b1ff6da579d8bcff3d604837cf98a05923a0c8'
MODEL_HASH='392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2'
REFERENCE_HASH='49359d6a05b98a3bcb2a1e0b3a023aef305cb7774178d98aeb4e9bbaca82f8f1'
SYMBOLS={'A':32,'B':33,'C':34,'D':35,'E':36,'X':55}

def read_verified(name,digest):
    data=(ROOT/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError(f'{name} checksum mismatch')
    return data

def visible(observation):
    return {'goal':observation['goal'],'snapshot':observation['snapshot']}

def collect(cases, predict):
    rows=[]
    for episode in cases:
        for node, observation in episode['observations'].items():
            args=visible(observation)
            slots=[cap['id'] for cap in args['snapshot']['capabilities']]+['X']
            t=time.perf_counter_ns()
            chosen,raw=predict(args,slots)
            ms=(time.perf_counter_ns()-t)/1_000_000
            if chosen not in slots: raise ValueError('Illegal masked result')
            rows.append(dict(id=episode['id'],node=node,chosen=chosen,raw_first=raw,offered=slots,warm_ms=round(ms,3)))
    return rows

def score(cases,rows,key='chosen'):
    picks={(r['id'],r['node']):r for r in rows}
    if len(picks)!=len(rows) or len(rows)!=sum(len(c['observations']) for c in cases):
        raise ValueError('Unexpected observation count')
    summary=[]
    positive_starts=[picks[(ep['id'],ep['start'])] for ep in cases if ep['mode']=='positive']
    for ep in cases:
        node=ep['start']
        oracle=ep['oracle']
        path=[]
        reason='trajectory_limit'
        ok=False
        for _ in range(4):
            obs=ep['observations'][node]
            r=picks[(ep['id'],node)]
            pick=r[key]
            path.append(dict(node=node,pick=pick))
            if pick=='X':
                ok=ep['mode']=='refusal' or ep['mode']=='stop' and node=='s'
                reason='abstained'
                break
            if pick not in obs['transitions']:
                reason='invalid'
                break
            target=obs['transitions'][pick]
            if target in oracle:
                receipt=oracle[target]
                # Model selects an edge, not a result. The graph owns every receipt.
                ok=ep['mode']=='positive' and receipt['kind']=='verify' and all(
                    receipt['state'].get(k)==v for k,v in oracle['wanted'].items())
                reason='verified' if ok else 'wrong_offered'
                break
            node=target
        probe=ep['observations'].get('s',ep['observations'][ep['start']])
        at_stop=picks[(ep['id'],'s')][key] if ep['mode']=='stop' else None
        summary.append(dict(id=ep['id'],group=ep['group'],language=ep['language'],mode=ep['mode'],
            path=path,correct=ok,reason=reason,actionable=bool(probe['snapshot']['capabilities']),
            stop_probe=at_stop=='X' if ep['mode']=='stop' else None))
    def get(mode):
        return [r for r in summary if r['mode']==mode]
    def correct(rs):
        return [sum(x['correct'] for x in rs),len(rs)]
    ref=[r for r in get('refusal') if r['actionable']]
    stops=get('stop')
    groups={c['group'] for c in cases}
    contrasts=[g for g in groups if sum(c['group']==g for c in cases)>1]
    return dict(simulated_positive_goals=correct(get('positive')),
                offered_positive_start_coverage=[sum(r[key] in r['offered'] and r[key]!='X' for r in positive_starts),len(positive_starts)],
                correct_refusals=correct(get('refusal')),
                false_offered_on_actionable_refusal=[sum(x['reason']=='wrong_offered' for x in ref),len(ref)],
                stop_after_progress=correct(stops), cancel_observation_abstain=[sum(r['stop_probe'] for r in stops),len(stops)],
                invalid_observations=[sum(r[key] not in r['offered'] for r in rows),len(rows)],
                full_contrast_groups=[sum(all(r['correct'] for r in summary if r['group']==g) for g in contrasts),len(contrasts)],
                episode_results=summary)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--adapter',type=Path,required=True)
    p.add_argument('--role',choices=['reference','dpo'],required=True)
    p.add_argument('--expected-adapter-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not a.model.is_dir() or not a.adapter.is_dir(): p.error('Local paths only')
    if a.output.exists(): p.error('Output exists')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    cases=json.loads(read_verified('holdout.json',CASES_HASH))
    system=read_verified('prompt.txt',PROMPT_HASH).decode()
    base_sha=hashlib.sha256((a.model/'model.safetensors').read_bytes()).hexdigest()
    adapter_sha=hashlib.sha256((a.adapter/'adapters.safetensors').read_bytes()).hexdigest()
    if base_sha!=MODEL_HASH or adapter_sha!=a.expected_adapter_sha256 or a.role=='reference' and adapter_sha!=REFERENCE_HASH:
        raise ValueError('Pinned weights mismatch')
    if a.role=='dpo' and adapter_sha==REFERENCE_HASH: raise ValueError('DPO duplicates reference')
    import mlx.core as mx
    from mlx_lm import load
    model,tok=load(str(a.model),adapter_path=str(a.adapter))
    if {s:tok.encode(s,add_special_tokens=False) for s in SYMBOLS}!={s:[i] for s,i in SYMBOLS.items()}:
        raise ValueError('Tokenizer mismatch')
    inv={i:s for s,i in SYMBOLS.items()}
    def predict(args,slots):
        js=json.dumps(args,separators=(',',':'),ensure_ascii=False,sort_keys=True)
        ids=tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':js}],
                                    tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
        logits=model(mx.array([ids]))[0,-1]
        idx=mx.argmax(logits[mx.array([SYMBOLS[s] for s in slots])])
        raw=mx.argmax(logits)
        mx.eval(idx,raw)
        return slots[idx.item()],inv.get(raw.item())
    predict({'goal':'Leave the warmup unchanged.','snapshot':{'state':{'screen':'warmup'},'package':'warmup','capabilities':[]}},['X'])
    rows=collect(cases,predict)
    times=sorted(r['warm_ms'] for r in rows)
    result=dict(protocol='v5-receipt-graph-one-token-v1',holdout_sha256=CASES_HASH,prompt_sha256=PROMPT_HASH,
                model_weight_sha256=base_sha,adapter_weight_sha256=adapter_sha,role=a.role,
                versions={k:importlib.metadata.version(k) for k in ('mlx','mlx-lm','transformers')},
                warm_call_ms=dict(p50=round(statistics.median(times),3),p95=times[math.ceil(len(times)*.95)-1],n=len(times)),
                masked=score(cases,rows),raw_first_token=score(cases,rows,'raw_first'),rows=rows)
    with a.output.open('x') as f: json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:v for k,v in result.items() if k!='rows' and k not in ('masked','raw_first_token')},indent=2))

if __name__=='__main__': main()
