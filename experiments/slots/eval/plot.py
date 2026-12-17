"""Render local paired metrics to a self-contained SVG, no plotting dependency."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape
from compare import paired
from evaluate import SYSTEM
import hashlib

def render(base,tuned):
 paired(base,tuned)
 parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="460" viewBox="0 0 1000 460" role="img" aria-labelledby="title desc">',
 '<title id="title">Freedive training lab model comparison</title>',
 '<desc id="desc">Paired synthetic Android goals and refusals, and warm Mac model latency. No device actions.</desc>',
 '<rect x="0" y="0" width="1000" height="460" rx="20" fill="#131821"/>']
 def text(x,y,value,size=15,color="#e7ecf4",weight=400):
  parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="system-ui,sans-serif" font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>')
 def bar(x,y,w,h,color):
  if w>0: parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="4" fill="{color}"/>')
 colors=("#8396b1","#65dec3")
 text(35,44,"Freedive · local post-training",26,weight=700)
 condition="shared explicit-JSON slot prompt" if base["prompt_sha256"]==hashlib.sha256(SYSTEM.encode()).hexdigest() else "explicit JSON, paired"
 text(35,68,"Qwen3-0.6B | frozen, synthetic Android states | "+condition,14,"#b1bdce")
 for k,label,x in ((0,"Base",797),(1,"QLoRA",876)):
  bar(x,85,12,12,colors[k]); text(x+18,96,label,13)
 text(35,121,"Behavior",19,weight=700)
 text(563,121,"Warm model-call latency",19,weight=700)
 parts.append('<line x1="540" y1="105" x2="540" y2="392" stroke="#333d4f"/>')
 for j,(key,label) in enumerate((("synthetic_completed_goals","Simulated goals completed"),("correct_refusals","Correct refusals"),("offered_action_on_refusal","Wrong action when refusal was due"),("invalid_responses","Invalid outputs (lower is better)"))):
  y=147+j*67
  text(35,y,label,14)
  for k,data in enumerate((base,tuned)):
   n,d=data["metrics"][key]; yy=y+9+k*19
   bar(35,yy,344,12,"#273041"); bar(35,yy,344*(n/d if d else 0),12,colors[k])
   text(392,yy+11,f"{n}/{d}",12)
 peak=max(x["metrics"]["warm_call_ms"]["p95"] for x in (base,tuned))
 for j,metric in enumerate(("p50","p95")):
  y=147+j*75
  text(563,y,metric,14)
  for k,data in enumerate((base,tuned)):
   result=data["metrics"]["warm_call_ms"][metric]; yy=y+9+k*19
   bar(563,yy,302,12,"#273041"); bar(563,yy,302*(result/peak if peak else 0),12,colors[k])
   text(878,yy+11,f"{result:.0f} ms",12)
 text(563,305,"42 snapshots per arm. Mac MLX only.",13,"#b1bdce")
 text(563,325,"No speech, device execution, or app transitions.",13,"#b1bdce")
 text(35,430,"Synthetic benchmark. No direct Skydive comparison or release-readiness claim.",13,"#b1bdce")
 parts.append("</svg>")
 return "\n".join(parts)+"\n"
if __name__=="__main__":
 p=argparse.ArgumentParser()
 p.add_argument("base",type=Path);p.add_argument("tuned",type=Path)
 p.add_argument("output",type=Path);a=p.parse_args()
 a.output.write_text(render(json.loads(a.base.read_text()),json.loads(a.tuned.read_text())))
