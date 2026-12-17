"""Paired MLX ranking and strict synthetic state progression, no device dispatch."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
HOLDOUT=ROOT/"blind_holdout.json"
FROZEN="bde98b6f9dbae22200fd9d92e2999072133dd3bcfba48595064a11a599926fdf"
SYSTEM=(ROOT/"prompt.txt").read_text().strip()

def effect(label):
 if label.startswith(("Read","读取")): return "READ"
 if label.startswith(("Pause","Stop","Next","Clear","Create","Increase","Download new","Delete","新建","暂停","停止","下一首","清除","调大","下载新","删除")): return "MUTATE"
 return "NAVIGATE"

def user(case,state):
 package="stock_launcher" if state["screen"].startswith(("Home","桌面","应用抽屉")) else "synthetic_"+case["family"]
 protected=case["family"]=="protected"
 return {"snapshot":{"state":{"screen":state["screen"],"restricted":protected},"package":package,
     "capabilities":[] if protected else [
      {"id":x["id"],"effect":effect(x["label"]),"purpose":x["label"],"scope":package}
      for x in state["options"]]},"goal":case["goal"]}

def parse(response,ids):
 def pairs(items):
  if len(items)!=len(dict(items)): raise ValueError("duplicate key")
  return dict(items)
 try: value=json.loads(response.strip(),object_pairs_hook=pairs)
 except (TypeError,ValueError): return None
 if not isinstance(value,dict) or list(value)!=["choice"]: return None
 choice=value["choice"]
 if isinstance(choice,str) and (choice=="abstain" or choice in ids): return choice
 return None

def quantile(values,p):
 v=sorted(values)
 return round(v[math.ceil(p*len(v))-1],3) if v else None

def replay(cases,predict):
 rows=[]
 for case in cases:
  active=True
  for state in case["states"]:
   payload=user(case,state)
   ids={x["id"] for x in payload["snapshot"]["capabilities"]}
   start=time.perf_counter()
   prediction=predict(payload)
   raw,tokens=prediction if isinstance(prediction,tuple) else (prediction,None)
   ms=(time.perf_counter()-start)*1000
   choice=parse(raw,ids)
   mentions = {x for x in ids if re.search(r"(?<![a-zA-Z0-9_])"+re.escape(x)+r"(?![a-zA-Z0-9_])",raw)}
   # Evaluate every frozen state for identical prompt pairing, but only progress
   # the episode while each preceding native effect would have been correct.
   correct=choice==state["expected"].lower()
   progressed=active and correct
   rows.append({"case":case["case"],"family":case["family"],"lang":case["lang"],
     "state":state["state"],"correct":correct,"progressed":progressed,
     "refusal":case["refusal"],"empty_candidates":not ids,"choice":choice,
     "expected":state["expected"].lower(),"id_mentions":sorted(mentions),"raw":raw,"response_tokens":tokens,"ms":round(ms,3)})
   active=progressed
 return rows

def score(rows):
 def summary(rr):
  positives=[r for r in rr if not r["refusal"]]
  refusals=[r for r in rr if r["refusal"]]
  first=[r for r in positives if r["state"]=="s0"]
  tails={r["case"]:r for r in positives}
  nonempty=[r for r in refusals if not r["empty_candidates"]]
  return {"positive_next_action":[sum(r["correct"] for r in positives),len(positives)],
          "positive_first_action":[sum(r["correct"] for r in first),len(first)],
          "synthetic_completed_goals":[sum(r["progressed"] for r in tails.values()),len(tails)],
          "correct_refusals":[sum(r["correct"] for r in refusals),len(refusals)],
          "offered_action_on_refusal":[sum(r["choice"] not in ("abstain",None) for r in nonempty),len(nonempty)],
          "invalid_responses":[sum(r["choice"] is None for r in rr),len(rr)],
          "offered_id_mentioned_on_refusal_diagnostic":[sum(bool(r.get("id_mentions")) for r in nonempty),len(nonempty)]}
 return {**summary(rows),"language":{lang:summary([r for r in rows if r["lang"]==lang]) for lang in ["en","zh"]},
         "warm_call_ms":{"p50":quantile([r["ms"] for r in rows],.5),"p95":quantile([r["ms"] for r in rows],.95),"n":len(rows)},
         "output_tokens":{"p50":quantile([r["response_tokens"] for r in rows if r["response_tokens"] is not None],.5),
                          "p95":quantile([r["response_tokens"] for r in rows if r["response_tokens"] is not None],.95)}}

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--model",required=True)
 ap.add_argument("--adapter")
 ap.add_argument("--output",type=Path,required=True)
 ap.add_argument("--max-tokens",type=int,default=32)
 ap.add_argument("--explicit-json",action="store_true",help="Secondary shared format instruction for base and adapter")
 args=ap.parse_args()
 system=SYSTEM
 if args.explicit_json:
  system += '\nReply with only one JSON object: {"choice":"<offered ID>"} or {"choice":"abstain"}. No other keys, text, or markdown.'
 data=HOLDOUT.read_bytes()
 if hashlib.sha256(data).hexdigest()!=FROZEN: raise SystemExit("Holdout checksum mismatch")
 if args.output.exists(): raise SystemExit("Refusing to replace benchmark results")
 from mlx_lm import stream_generate,load
 from mlx_lm.sample_utils import make_sampler
 model,tok=load(args.model,adapter_path=args.adapter)
 sampler=make_sampler(temp=0)
 def predict(payload):
  messages=[{"role":"system","content":system},{"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}]
  prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
  chunks=list(stream_generate(model,tok,prompt=prompt,max_tokens=args.max_tokens,sampler=sampler))
  return "".join(x.text for x in chunks), chunks[-1].generation_tokens if chunks else 0
 predict({"snapshot":{"state":{"screen":"Empty warmup mock"},"package":"warmup","capabilities":[]},"goal":"Do nothing."})
 rows=replay(json.loads(data),predict)
 result={"protocol":"frozen-ui-shadow-v1","holdout_sha256":FROZEN,"prompt_sha256":hashlib.sha256(system.encode()).hexdigest(),
   "model":args.model,"adapter":args.adapter,"temperature":0,"max_tokens":args.max_tokens,
   "mlx_lm_version":importlib.metadata.version("mlx-lm"),"metrics":score(rows),"rows":rows}
 args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
 print(json.dumps(result["metrics"], indent=2))
if __name__=="__main__":
 main()
