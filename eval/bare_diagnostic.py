"""Diagnostic only: accept a bare offered ID or bare lowercase abstain; no prose."""
import argparse
import json
from pathlib import Path
from evaluate import HOLDOUT, score, user
if __name__ == "__main__":
 ap=argparse.ArgumentParser()
 ap.add_argument("report",type=Path)
 args=ap.parse_args()
 data=json.loads(args.report.read_text())
 cases={x["case"]:x for x in json.loads(HOLDOUT.read_bytes())}
 active={}
 for r in data["rows"]:
  c=cases[r["case"]]
  s=next(x for x in c["states"] if x["state"]==r["state"])
  ids={x["id"] for x in user(c,s)["snapshot"]["capabilities"]}
  raw=r["raw"].strip()
  r["id_mentions"]=[x for x in sorted(ids) if x in raw]
  if r["choice"] is None and (raw in ids or raw=="abstain"):
   r["choice"]=raw
  r["correct"]=r["choice"]==r["expected"]
  r["progressed"]=active.get(r["case"],True) and r["correct"]
  active[r["case"]]=r["progressed"]
 print(json.dumps(score(data["rows"]),indent=2))
