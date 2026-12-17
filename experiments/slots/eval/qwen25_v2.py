"""Replay the frozen v2 benchmark through one offline CPU GGUF backend."""
import argparse
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time


DEFAULT_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
WARMUP={"snapshot":{"state":{"screen":"Empty warmup mock"},"package":"warmup","capabilities":[]},"goal":"Do nothing."}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def request(port, key, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body).encode(),
                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {data}")
        return data
    finally:
        conn.close()


def evaluate(args):
    spec = importlib.util.spec_from_file_location("evaluate", args.harness / "evaluate.py")
    source = importlib.util.module_from_spec(spec)
    sys.modules["evaluate"] = source
    spec.loader.exec_module(source)
    sys.path.insert(0, str(args.harness))
    from fence_diagnostic import diagnose

    data = source.HOLDOUT.read_bytes()
    if hashlib.sha256(data).hexdigest() != source.FROZEN:
        raise SystemExit("Holdout checksum mismatch")
    result_path = args.output / "qwen25.json"
    diagnostic = args.output / "qwen25-fence-diagnostic.json"
    logfile = args.output / "llama.log"
    if any(path.exists() for path in (result_path,diagnostic,logfile)):
        raise SystemExit("Refusing to replace benchmark outputs")
    model_sha = sha(args.model)
    if model_sha != DEFAULT_SHA:
        raise SystemExit("Unexpected Qwen2.5-1.5B GGUF SHA-256")
    server_sha = sha(args.server)
    version = subprocess.check_output([str(args.server),"--version"],stderr=subprocess.STDOUT,text=True).strip()
    if "13361" not in version:
        raise SystemExit("Unexpected llama.cpp build: "+version)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        port=listener.getsockname()[1]
    key=secrets.token_hex(24)
    key_path=args.output / "session.key"
    fd=os.open(key_path,os.O_WRONLY | os.O_CREAT | os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as file:
        file.write(key+"\n")
    command=[str(args.server),"--model",str(args.model),"--alias","qwen25-local","--host","127.0.0.1",
             "--port",str(port),"--offline","--no-webui","--no-webui-mcp-proxy","--api-key-file",str(key_path),
             "--threads","2","--threads-batch","2","--gpu-layers","0","--ctx-size","1024","--parallel","1"]
    with logfile.open("x") as log:
        proc=None
        try:
            proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            deadline=time.monotonic()+25
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama.cpp startup failed ({proc.returncode})")
                try:
                    if request(port,key,"/health").get("status")=="ok":
                        break
                except (OSError,RuntimeError):
                    time.sleep(.2)
            else:
                raise RuntimeError("llama.cpp readiness timeout")

            finish_reasons=[]
            message_hashes=[]
            def predict(payload):
                messages=[{"role":"system","content":source.SYSTEM},
                          {"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"),sort_keys=True)}]
                message_hashes.append(hashlib.sha256(json.dumps(messages,ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()).hexdigest())
                response=request(port,key,"/v1/chat/completions",
                    {"model":"qwen25-local","messages":messages,"temperature":0,"max_tokens":32,"stream":False,
                     "repeat_penalty":1.0,"presence_penalty":0,"frequency_penalty":0})
                option,=response["choices"]
                finish_reasons.append(option["finish_reason"])
                return option["message"]["content"], response["usage"]["completion_tokens"]

            predict(WARMUP)
            rows=source.replay(json.loads(data),predict)
            for row,reason,hash_ in zip(rows,finish_reasons[1:],message_hashes[1:],strict=True):
                row["finish_reason"]=reason
                row["messages_sha256"]=hash_
            result={"protocol":"frozen-ui-shadow-v2-neutral-package","holdout_sha256":source.FROZEN,
                "prompt_sha256":hashlib.sha256(source.SYSTEM.encode()).hexdigest(),
                "backend":"llama.cpp b13361 / CPU 2 threads / loopback completion (timings not comparable to MLX)",
                "native_chat_template":True,"model":"Qwen2.5-1.5B-Instruct Q4_K_M GGUF",
                "model_sha256":model_sha,"binary_sha256":server_sha,"version":version,"temperature":0,
                "max_tokens":32,"schema_constraints":False,"retries":0,"metrics":source.score(rows),"rows":rows}
            result_path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
            diag=diagnose(json.loads(result_path.read_text()))
            diag["diagnostic"]="single exact whole Markdown JSON fence removal only"
            diagnostic.write_text(json.dumps(diag,indent=2,ensure_ascii=False)+"\n")
            print(json.dumps({"raw":result["metrics"],"fence_diagnostic":diag["metrics"]},indent=2))
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            key_path.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--server",type=Path,required=True)
    evaluate(parser.parse_args())
