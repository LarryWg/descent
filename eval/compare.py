"""Compare reports from identical frozen cases, prompt, and generation policy."""
import argparse
import json
from pathlib import Path
def paired(base,tuned):
 for key in ("protocol","holdout_sha256","prompt_sha256","temperature","max_tokens","mlx_lm_version","model"):
  if base[key]!=tuned[key]: raise ValueError(f"Different {key}")
 b,t=base["rows"],tuned["rows"]
 if len(b)!=len(t) or any((x["case"],x["state"],x["expected"])!=(y["case"],y["state"],y["expected"]) for x,y in zip(b,t)):
  raise ValueError("Rows are not paired")
 def dif(a,z,k):
  return {"wins":sum(y[k] and not x[k] for x,y in zip(a,z)),
          "losses":sum(x[k] and not y[k] for x,y in zip(a,z)),"n":len(a)}
 vb=[r for r in b if not r["refusal"]]
 vt=[r for r in t if not r["refusal"]]
 return {"positive_next_choice":dif(vb,vt,"correct"),
         "synthetic_completed_goal":dif(list({r["case"]:r for r in vb}.values()),list({r["case"]:r for r in vt}.values()),"progressed"),
         "correct_refusal":dif([r for r in b if r["refusal"]],[r for r in t if r["refusal"]],"correct")}
if __name__=="__main__":
 ap=argparse.ArgumentParser()
 ap.add_argument("base",type=Path)
 ap.add_argument("adapter",type=Path)
 args=ap.parse_args()
 b,t=(json.loads(p.read_text()) for p in (args.base,args.adapter))
 print(json.dumps({"base":b["metrics"],"tuned":t["metrics"],"paired":paired(b,t)},indent=2))
