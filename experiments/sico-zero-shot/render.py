"""Render frozen holdout states as 1080x2400 phone screens with option boxes."""
import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import PIL
from PIL import Image, ImageDraw, ImageFont, features

REPO = Path(__file__).resolve().parents[2]
HOLDOUT = REPO / "eval" / "blind_holdout.json"
FROZEN = "bde98b6f9dbae22200fd9d92e2999072133dd3bcfba48595064a11a599926fdf"
OUT = REPO / "generated" / "sico-zero-shot" / "screens"
PROTOCOL = "sico-zero-shot-render-v1"
WIDTH, HEIGHT = 1080, 2400
FONTS = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)
BG, BAR, BAR_TEXT, ROW, ROW_EDGE, TEXT, MUTED = (
    "#FFFFFF", "#1E3A5F", "#FFFFFF", "#EEF2F7", "#C5CED9", "#1A1A1A", "#7A8594")
MARGIN, STATUS_H, ROW_H, ROW_GAP = 48, 96, 200, 32


class Fonts:
    def __init__(self, path=None):
        path = path or next((p for p in FONTS if Path(p).is_file()), None)
        self.path = Path(path) if path else None
        if self.path is None:
            print("warning: no CJK font found; Chinese labels will not render", file=sys.stderr)
        self.cache = {}

    def get(self, size):
        if size not in self.cache:
            self.cache[size] = (ImageFont.truetype(str(self.path), size) if self.path
                                else ImageFont.load_default(size))
        return self.cache[size]

    def info(self):
        font = self.get(48)
        name = " ".join(font.getname()) if hasattr(font, "getname") else "pillow-default"
        if self.path is None:
            return {"file": None, "name": name, "sha256": None, "cjk": False}
        return {"file": self.path.name, "name": name, "cjk": True,
                "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}


def wrap(draw, text, font, width):
    lines, line = [], ""
    for char in text:
        if draw.textlength(line + char, font=font) <= width or not line:
            line += char
            continue
        cut = line.rfind(" ")
        if cut > 0 and char != " ":
            lines.append(line[:cut])
            line = line[cut + 1:] + char
        else:
            lines.append(line.rstrip())
            line = char.lstrip()
    if line:
        lines.append(line)
    return lines


def draw_state(case, state, fonts):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    title, _, subtitle = state["screen"].partition(" · ")
    hidden = case["family"] == "protected"  # no readable labels, as in eval/evaluate.py
    inner = WIDTH - 2 * MARGIN
    title_lines = wrap(draw, title, fonts.get(64), inner)
    sub_lines = wrap(draw, subtitle, fonts.get(42), inner) if subtitle else []
    bar_bottom = STATUS_H + 48 + 84 * len(title_lines) + 60 * len(sub_lines) + 40
    draw.rectangle((0, 0, WIDTH, bar_bottom), fill=BAR)
    draw.text((MARGIN, STATUS_H // 2), "12:00", font=fonts.get(36), fill=BAR_TEXT, anchor="lm")
    draw.rounded_rectangle((WIDTH - 130, 34, WIDTH - MARGIN, 62), radius=6, outline=BAR_TEXT, width=3)
    draw.rectangle((WIDTH - 124, 40, WIDTH - 80, 56), fill=BAR_TEXT)
    y = STATUS_H + 48
    for line in title_lines:
        draw.text((MARGIN, y), line, font=fonts.get(64), fill=BAR_TEXT)
        y += 84
    for line in sub_lines:
        draw.text((MARGIN, y), line, font=fonts.get(42), fill="#D6E0EC")
        y += 60
    boxes, labels = {}, {}
    top = bar_bottom + 48
    if hidden:
        draw.rectangle((0, bar_bottom, WIDTH, HEIGHT - 120), fill="#D9D9D9")
    else:
        for option in state["options"]:
            box = (MARGIN, top, WIDTH - MARGIN, top + ROW_H)
            draw.rounded_rectangle(box, radius=28, fill=ROW, outline=ROW_EDGE, width=3)
            draw.text((MARGIN + 56, top + ROW_H // 2), option["label"], font=fonts.get(52), fill=TEXT, anchor="lm")
            cx, cy = WIDTH - MARGIN - 64, top + ROW_H // 2
            draw.line((cx - 14, cy - 26, cx + 12, cy, cx - 14, cy + 26), fill=MUTED, width=6)
            boxes[option["id"]] = list(box)
            labels[option["id"]] = option["label"]
            top += ROW_H + ROW_GAP
    draw.rounded_rectangle((WIDTH // 2 - 110, HEIGHT - 52, WIDTH // 2 + 110, HEIGHT - 40), radius=6, fill="#9AA3AD")
    sidecar = {"case": case["case"], "state": state["state"], "screen": state["screen"],
               "size": [WIDTH, HEIGHT], "options_hidden": hidden, "boxes": boxes, "labels": labels}
    return image, sidecar


def png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def render(out, font=None):
    data = HOLDOUT.read_bytes()
    if hashlib.sha256(data).hexdigest() != FROZEN:
        raise SystemExit("Holdout checksum mismatch")
    out.mkdir(parents=True, exist_ok=True)
    fonts = Fonts(font)
    states = []
    for case in json.loads(data):
        for state in case["states"]:
            image, sidecar = draw_state(case, state, fonts)
            stem = f"{case['case']}_{state['state']}"
            png = png_bytes(image)
            (out / f"{stem}.png").write_bytes(png)
            (out / f"{stem}.json").write_text(json.dumps(sidecar, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            states.append({"case": case["case"], "state": state["state"], "image": f"{stem}.png",
                           "boxes": f"{stem}.json", "sha256": hashlib.sha256(png).hexdigest(),
                           "pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest()})
    manifest = {"protocol": PROTOCOL, "diagnostic": "rendered copy of eval/blind_holdout.json, not the frozen text benchmark",
                "holdout_sha256": FROZEN, "size": [WIDTH, HEIGHT], "font": fonts.info(),
                "pillow": PIL.__version__, "freetype": features.version("freetype2"), "zlib": features.version("zlib"),
                "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "states": states}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--font", help="TrueType/TTC font with CJK glyphs; overrides the search list")
    args = parser.parse_args(argv)
    manifest = render(args.out, args.font)
    print(f"{len(manifest['states'])} states -> {args.out} ({manifest['font']['name']})")


if __name__ == "__main__":
    main()
