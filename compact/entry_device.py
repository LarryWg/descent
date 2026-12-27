"""Run the revised graph on the same disposable calculator and system app tasks."""

import argparse
import json
from types import SimpleNamespace

import torch

import device_eval
from compact import entry_export, layout_policy, live
from compact.android import on_device
from compact.entry import Entry, implicit_launcher, single_keys


class DeviceMenus:
    def __init__(self, android):
        self.android = android

    def predict(self, row):
        if implicit_launcher(row):
            raise ValueError("The Android probe only reads action scores")
        return self.android.predict(single_keys(row))

    def __call__(self, row):
        return self.predict(row)["prediction"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layouts", action="store_true")
    layouts = p.parse_args().layouts
    device_eval.check_device()
    study = layout_policy if layouts else entry_export
    study.validate()
    folder = study.DEST
    torch.set_num_threads(2)
    args = SimpleNamespace(
        model=folder.name,
        output="verified",
        split="test",
        suites=["calculator"] if layouts else ["calculator", "device"],
        seed=502,
        draws=None,
        limit=None,
        android=True,
        int8=True,
    )
    torch.manual_seed(args.seed)
    policy = Entry(folder / "portable")
    out = folder / args.output
    out.mkdir(mode=0o700)
    (out / "settings.json").write_text(
        json.dumps({**vars(args), "sha256": policy.sha}, indent=2)
    )
    with on_device(policy, live.SERIAL, out) as android:
        live.evaluate(args, DeviceMenus(android), out)


if __name__ == "__main__":
    main()
