import json
from pathlib import Path

import modal

app = modal.App("descent-pip-pilot")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "transformers==4.53.3", "peft==0.16.0")
    .add_local_python_source("pilot")
)


@app.function(image=image, gpu="L4", timeout=480, retries=0, max_containers=1)
def train():
    from pilot import run

    return run()


@app.local_entrypoint()
def main():
    results, adapters = train.remote()
    Path("results.json").write_text(json.dumps(results, indent=2))
    Path("adapters.zip").write_bytes(adapters)
