"""Build dev-only verified traces by reusing the V11 training engine and prompt."""
import argparse
import hashlib
import json
from pathlib import Path

from dev_scenes import DEV_DOMAINS
from generate import generate
from scenes import DOMAINS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    out = p.parse_args().out
    if {d[0] for d in DEV_DOMAINS} & {d[0] for d in DOMAINS}:
        raise ValueError("Development family overlaps training")
    rows, traces, manifest = generate(DEV_DOMAINS)
    manifest["protocol"] = "v11-offline-scripted-synthetic-dev-only"
    manifest["provenance"] = "independently authored dev-only domains using the common deterministic V11 engine; no holdout"
    manifest["valid_sha256"] = manifest.pop("train_sha256")
    manifest["release_gate"] = "synthetic development only, not the independent frozen evaluation"
    manifest["app_families"] = [d[0] for d in DEV_DOMAINS]
    root = Path(__file__).resolve().parent
    manifest["source_sha256"].update({
        name:hashlib.sha256((root/name).read_bytes()).hexdigest()
        for name in ("dev_scenes.py","generate_dev.py")
    })
    out.mkdir()
    (out/"valid.jsonl").write_bytes(rows)
    (out/"trace_provenance.json").write_bytes(traces)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    main()
