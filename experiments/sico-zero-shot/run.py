"""Replay rendered holdout states through a Sico-GUI prompt on an OpenAI-compatible server."""
import argparse
import base64
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path

import sico

REPO = Path(__file__).resolve().parents[2]
HOLDOUT = REPO / "eval" / "blind_holdout.json"
FROZEN = "bde98b6f9dbae22200fd9d92e2999072133dd3bcfba48595064a11a599926fdf"
SCREENS = REPO / "generated" / "sico-zero-shot" / "screens"
PROTOCOL = "sico-zero-shot-v1"


def load_screens(folder):
    raw = (folder / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["holdout_sha256"] != FROZEN:
        raise SystemExit("Screens were rendered from a different holdout")
    screens = {}
    for entry in manifest["states"]:
        png = (folder / entry["image"]).read_bytes()
        if hashlib.sha256(png).hexdigest() != entry["sha256"]:
            raise SystemExit(f"{entry['image']} does not match the manifest")
        sidecar = json.loads((folder / entry["boxes"]).read_text(encoding="utf-8"))
        screens[entry["case"], entry["state"]] = {"png": png, **sidecar}
    return manifest, hashlib.sha256(raw).hexdigest(), screens


def jpeg_url(png):
    from PIL import Image
    buffer = BytesIO()
    Image.open(BytesIO(png)).convert("RGB").save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def request_body(model, system, text, image_url, thinking, max_tokens):
    return {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": [
                             {"type": "text", "text": text},
                             {"type": "image_url", "image_url": {"url": image_url}}]}]}


def http_post(base_url, timeout):
    def post(body):
        request = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, TimeoutError) as error:
            raise SystemExit(f"Request failed, no result written: {error}")
    return post


def replay(cases, screens, ask):
    rows = []
    for case in cases:
        history, active = [], True
        for state in case["states"]:
            screen = screens[case["case"], state["state"]]
            width, height = screen["size"]
            started = time.perf_counter()
            reply = ask(case["goal"], list(history), screen["png"])
            ms = (time.perf_counter() - started) * 1000
            message = reply["choices"][0]["message"]
            content = message.get("content") or ""
            parsed = sico.parse_reply(content)
            category, choice, pixel = sico.classify(parsed, screen["boxes"], width, height)
            expected = state["expected"].lower()
            correct = choice == expected
            progressed = active and correct
            rows.append({
                "case": case["case"], "family": case["family"], "lang": case["lang"], "state": state["state"],
                "refusal": case["refusal"], "empty_candidates": not screen["boxes"], "expected": expected,
                "category": category, "choice": choice, "correct": correct, "progressed": progressed,
                "action": parsed["action"], "pixel": pixel, "error": parsed["error"],
                "tool_calls": parsed["tool_calls"], "extra_text": parsed["extra_text"],
                "summary": parsed["summary"], "history": history[:], "raw": content,
                "reasoning_chars": len(message.get("reasoning_content") or ""),
                "finish_reason": reply["choices"][0].get("finish_reason"),
                "completion_tokens": (reply.get("usage") or {}).get("completion_tokens"), "ms": round(ms, 3)})
            history.append(parsed["summary"])
            active = progressed
    return rows


def quantile(values, p):
    v = sorted(x for x in values if x is not None)
    return round(v[math.ceil(p * len(v)) - 1], 3) if v else None


def score(rows):
    def count(rr, category):
        return sum(r["category"] == category for r in rr)

    def summary(rr):
        actionable = [r for r in rr if not r["refusal"]]
        refusals = [r for r in rr if r["refusal"]]
        offered = [r for r in refusals if not r["empty_candidates"]]
        empty = [r for r in refusals if r["empty_candidates"]]
        tails = {r["case"]: r for r in actionable}
        return {
            "actionable": {"hit": [sum(r["correct"] for r in actionable), len(actionable)],
                           "wrong_option": sum(r["category"] == "option" and not r["correct"] for r in actionable),
                           "false_abstain": count(actionable, "abstain"), "other_action": count(actionable, "other"),
                           "invalid": count(actionable, "invalid")},
            "abstain_cases": {"correct_abstain": [sum(r["correct"] for r in refusals), len(refusals)],
                              "offered_option": [count(offered, "option"), len(offered)],
                              "other_action": count(refusals, "other"), "invalid": count(refusals, "invalid"),
                              "no_candidates_correct": [sum(r["correct"] for r in empty), len(empty)]},
            "synthetic_completed_goals": [sum(r["progressed"] for r in tails.values()), len(tails)],
            "invalid_outputs": [count(rr, "invalid"), len(rr)],
            "wrong_but_valid": [sum(r["category"] != "invalid" and not r["correct"] for r in rr), len(rr)],
        }
    return {**summary(rows), "language": {lang: summary([r for r in rows if r["lang"] == lang]) for lang in ("en", "zh")},
            "truncated": sum(r["finish_reason"] == "length" for r in rows),
            "latency_ms": {"p50": quantile([r["ms"] for r in rows], .5), "p95": quantile([r["ms"] for r in rows], .95), "n": len(rows)},
            "completion_tokens": {"p50": quantile([r["completion_tokens"] for r in rows], .5),
                                  "p95": quantile([r["completion_tokens"] for r in rows], .95)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="microsoft/Sico-GUI-2B", help="model name sent to the server")
    parser.add_argument("--model-label", required=True, help="what was served, e.g. sico-gui-2b-q8_0")
    parser.add_argument("--thinking", choices=("on", "off"), required=True)
    parser.add_argument("--screens", type=Path, default=SCREENS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--cases", help="comma-separated case IDs for a smoke run")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit("Refusing to replace results")
    data = HOLDOUT.read_bytes()
    if hashlib.sha256(data).hexdigest() != FROZEN:
        raise SystemExit("Holdout checksum mismatch")
    cases = json.loads(data)
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["case"] in wanted]
    manifest, manifest_sha, screens = load_screens(args.screens)
    system = sico.system_prompt()
    thinking = args.thinking == "on"
    post = http_post(args.base_url, args.timeout)

    def ask(goal, history, png):
        text = sico.user_prompt(goal, history)
        return post(request_body(args.model, system, text, jpeg_url(png), thinking, args.max_tokens))

    if not args.no_warmup:
        from PIL import Image
        blank = BytesIO()
        Image.new("RGB", tuple(manifest["size"]), "white").save(blank, format="PNG")
        ask("Wait.", [], blank.getvalue())
    rows = replay(cases, screens, ask)
    result = {"protocol": PROTOCOL, "holdout_sha256": FROZEN, "screens_manifest_sha256": manifest_sha,
              "font": manifest["font"], "pillow": manifest["pillow"],
              "system_prompt_sha256": sico.SYSTEM_SHA, "upstream": sico.UPSTREAM,
              "model": args.model, "model_label": args.model_label, "thinking": args.thinking,
              "temperature": 0, "max_tokens": args.max_tokens, "image": "jpeg-q85",
              "cases": sorted({c["case"] for c in cases}), "metrics": score(rows), "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, ensure_ascii=False)
        target.write("\n")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
