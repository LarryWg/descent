import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import render
    from PIL import Image
except ImportError:
    render = None


@unittest.skipUnless(render, "Pillow is not installed")
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.a, cls.b = Path(cls.tmp.name, "a"), Path(cls.tmp.name, "b")
        cls.manifest = render.render(cls.a)
        render.render(cls.b)
        cls.cases = json.loads(render.HOLDOUT.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_output_is_byte_identical_across_runs(self):
        files = sorted(p.name for p in self.a.iterdir())
        self.assertEqual(files, sorted(p.name for p in self.b.iterdir()))
        self.assertEqual(42 * 2 + 1, len(files))
        for name in files:
            self.assertEqual((self.a / name).read_bytes(), (self.b / name).read_bytes(), name)

    def test_holdout_is_unchanged_and_font_is_recorded(self):
        self.assertEqual(render.FROZEN, hashlib.sha256(render.HOLDOUT.read_bytes()).hexdigest())
        self.assertEqual(42, len(self.manifest["states"]))
        self.assertIn("name", self.manifest["font"])
        self.assertIn("sha256", self.manifest["font"])

    def test_boxes_match_options_and_stay_inside_the_screen(self):
        for case in self.cases:
            for state in case["states"]:
                stem = f"{case['case']}_{state['state']}"
                sidecar = json.loads((self.a / f"{stem}.json").read_text(encoding="utf-8"))
                image = Image.open(self.a / f"{stem}.png")
                self.assertEqual((1080, 2400), image.size)
                boxes = sidecar["boxes"]
                if case["family"] == "protected":
                    self.assertEqual({}, boxes)
                    continue
                self.assertEqual([o["id"] for o in state["options"]], list(boxes))
                previous_bottom = 0
                for x0, y0, x1, y1 in boxes.values():
                    self.assertTrue(0 <= x0 < x1 <= 1080 and 0 <= y0 < y1 <= 2400)
                    self.assertGreaterEqual(y1 - y0, 96)
                    self.assertGreater(y0, previous_bottom)
                    previous_bottom = y1
                    self.assertEqual(Image.new("RGB", (1, 1), render.ROW).getpixel((0, 0)),
                                     image.getpixel((x0 + 20, (y0 + y1) // 2)))
                    self.assertEqual((255, 255, 255), image.getpixel(((x0 + x1) // 2, y1 + 8)))
                    label = image.crop((x0 + 40, y0 + 20, x1 - 120, y1 - 20)).convert("L")
                    self.assertGreater(label.getextrema()[1] - label.getextrema()[0], 100)

    def test_goal_and_expected_answer_do_not_affect_the_screen(self):
        fonts = render.Fonts()
        case = next(c for c in self.cases if c["case"] == "e001")
        state = case["states"][0]
        image, sidecar = render.draw_state(case, state, fonts)
        other, other_sidecar = render.draw_state(dict(case, goal="Something else", refusal=True),
                                                 dict(state, expected="ABSTAIN"), fonts)
        self.assertEqual(render.png_bytes(image), render.png_bytes(other))
        self.assertEqual(sidecar, other_sidecar)


if __name__ == "__main__":
    unittest.main()
