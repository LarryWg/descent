"""Check Android observations against the locked splits before scoring."""

import tarfile

from approval.data import ROOT as ORIGINAL
from approval.data import digest, dump
from approval.train import read
from confirmation.data import NATIVE, ROOT, examples, strip
from confirmation.model import description


def prepare():
    from followup.study import screens

    reg = read(ROOT / "registration.json")
    if any(digest(k) != v for k, v in reg["sha256"].items()):
        raise ValueError("Changed data or source after registration")
    test = read(NATIVE / "test.json")
    dev = read(NATIVE / "dev.json")
    if examples(dev) != read(ROOT / "optimization.json")["dev"]:
        raise ValueError("Development controls differ on Android")
    truth = read(ROOT / "answers.json")
    by_key = {r["id"]: r for r in test}
    if len(by_key) != len(test) or len(test) != len(truth) or len(test) != 320:
        raise ValueError("Unexpected native test")
    records = [by_key[r["id"]] for r in truth]
    if strip(records) != read(ROOT / "audit.json"):
        raise ValueError("Unexpected test observations")
    images = {}
    inputs = []
    for r, expected in zip(records, truth, strict=True):
        if any(r[k] != v for k, v in expected.items()):
            raise ValueError("Unexpected native record")
        path = NATIVE / (r["id"].rsplit("-", 1)[0] + ".jpg")
        code = digest(path)
        images[code] = path
        description(r["input"])
        inputs.append({"screen": r["input"], "jpeg": code})
    if len(images) != 64:
        raise ValueError("Duplicate native screenshots")
    prior_inputs = []
    prior_truth = []
    earlier = read(ORIGINAL / "test.json")
    for row, ref in zip(earlier, read(ORIGINAL / "truth.json"), strict=True):
        if "screen" in row:
            prior_inputs.append(row["screen"])
            prior_truth.append(ref)
    for r in screens(False):
        prior_inputs.append(
            {k: r[k] for k in ("app", "goal", "history", "rows", "actions")}
        )
        prior_truth.append(
            {"id": r["id"], "group": "form-" + r["kind"], "target": r["target"]}
        )
    if len(prior_inputs) != 608:
        raise ValueError("Wrong replay size")
    for obs in prior_inputs:
        description(obs)
    dump(ROOT / "native.json", inputs)
    dump(ROOT / "prior.json", prior_inputs)
    dump(ROOT / "prior-truth.json", prior_truth)
    paths = {k: ROOT / k for k in ("native.json", "prior.json", "audit.json")}
    paths.update({"images/" + code + ".jpg": path for code, path in images.items()})
    with tarfile.open(ROOT / "evaluate.tar", "w") as bundle:
        for key, path in paths.items():
            bundle.add(path, arcname=key, recursive=False)
    dump(
        ROOT / "verification.json",
        {
            "android_screens": len(images),
            "dev_screens": len(dev) // 5,
            "hashes": {
                p: digest(ROOT / p)
                for p in (
                    "native.json",
                    "prior.json",
                    "prior-truth.json",
                    "audit.json",
                    "evaluate.tar",
                )
            },
            "registered": digest(ROOT / "registration.json"),
        },
    )
    print(
        "Verified",
        len(dev),
        "development requests,",
        len(test),
        "test requests,",
        len(prior_inputs),
        "prior examples",
    )
    print("Evaluation bundle", digest(ROOT / "evaluate.tar"))


if __name__ == "__main__":
    prepare()
