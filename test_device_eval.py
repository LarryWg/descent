import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import device_eval as lab


def layout(content, app=lab.SETTINGS):
    raw = f'<hierarchy rotation="0"><node package="{app}">{content}</node></hierarchy>'
    return lab.Screen(raw.encode(), app)


def button(label, app=lab.SETTINGS, box="[50,120][590,240]"):
    return (
        f'<node package="{app}" clickable="true" enabled="true" bounds="{box}">'
        f'<node text="{label}"/></node>'
    )


class DeviceTest(unittest.TestCase):
    def test_live_stop_is_scored_without_another_dispatch(self):
        start = layout(
            '<node resource-id="homepage_title" text="Settings"/>' + button("Battery")
        )
        arrived = layout(
            '<node resource-id="collapsing_toolbar" text="Data Saver"/>'
            '<node resource-id="switch_text" text="Use Data Saver"/>'
            + button("Battery")
        )
        for proposed in (None, 101):
            seen = []

            def policy(record, seen=seen, proposed=proposed):
                seen.append(record)
                return proposed if record["history"] else 1

            with (
                tempfile.TemporaryDirectory() as folder,
                patch.object(lab, "reset"),
                patch.object(lab, "check_device"),
                patch.object(lab, "snapshot", return_value="image-hash"),
                patch.object(lab, "shell") as shell,
                patch.object(lab, "observe", side_effect=[start, start, arrived]),
            ):
                result, _ = lab.trial(
                    lab.DEV[0], policy, Path(folder) / "case", limit=1, score_stop=True
                )
            self.assertEqual(result["outcome"], "verified")
            self.assertEqual(result["dispatches"], 1)
            self.assertEqual(result["stopped_after_success"], proposed is None)
            self.assertEqual(seen[-1]["rows"][0][0], 101)
            self.assertEqual(seen[-1]["history"], ["Battery"])
            self.assertEqual(set(seen[-1]), {"app", "goal", "history", "rows", "image"})
            self.assertEqual(shell.call_count, 1)

    def test_visible_readouts_cannot_be_executed(self):
        screen = layout(
            button("Explore")
            + f'<node package="{lab.SETTINGS}" text="Exhibit" bounds="[0,15][400,100]"/>'
            + f'<node package="{lab.SETTINGS}" visible-to-user="false" text="Hidden" bounds="[0,150][80,200]"/>'
            + '<node package="other" text="Ignore" bounds="[10,30][100,80]"/>'
        )
        rows = screen.visible_rows(100)
        self.assertEqual(
            [(r[1], r[3]) for r in rows], [("Explore", "tap"), ("Exhibit", "")]
        )
        self.assertEqual(screen.rows(100), rows[:1])
        with self.assertRaises(ValueError):
            lab.choose(screen, rows[-1][0], 100)

    def test_reset_rejects_another_emulator_before_mutating(self):
        with (
            patch.object(lab, "shell", return_value="Personal") as shell,
            self.assertRaises(RuntimeError),
        ):
            lab.reset(lab.CLOCK)
        shell.assert_called_once_with("getprop", "ro.boot.qemu.avd_name")

    def test_foreign_and_private_windows(self):
        with self.assertRaises(RuntimeError):
            layout('<node password="true"/>')
        with self.assertRaises(RuntimeError):
            lab.Screen(
                b'<hierarchy rotation="0"><node package="other"/></hierarchy>',
                lab.CLOCK,
            )

    def test_normalized_visible_targets(self):
        screen = layout(button("Battery") + button("gone", box="[0,2400][100,2398]"))
        self.assertEqual(
            screen.match("Battery").row(104),
            [104, "Battery", "button", "tap", [46, 50, 546, 100]],
        )
        for choice in (True, 1, 100, 102):
            with self.assertRaises(ValueError):
                lab.choose(screen, choice, 100)
        with self.assertRaises(ValueError):
            lab.choose(layout(button("same") * 2), 1, 0)

    def test_drawer_hides_underlying_content(self):
        body = button("Images", lab.FILES) + '<node resource-id="drawer_roots">'
        screen = layout(body + button("Recent", lab.FILES) + "</node>", lab.FILES)
        self.assertEqual([c.label for c in screen.controls], ["Recent"])

    def test_verification_checks_state_and_heading(self):
        saver = lab.DEV[0]
        title = '<node resource-id="collapsing_toolbar" text="Data Saver"/>'
        switch = '<node resource-id="switch_text" text="Use Data Saver"/>'
        self.assertFalse(saver.verified(layout(title)))
        self.assertFalse(saver.verified(layout(switch)))
        self.assertFalse(saver.verified(layout(title + switch, lab.FILES)))
        self.assertTrue(saver.verified(layout(title + switch)))
        goal = lab.files("example", "Find large images", "Images", "Large files")
        crumb = '<node resource-id="breadcrumb_text" text="Images"/>'
        option = '<node text="Large files" checked="true"/>'
        self.assertFalse(
            goal.verified(layout(crumb + option.replace("true", "false"), lab.FILES))
        )
        self.assertTrue(goal.verified(layout(crumb + option, lab.FILES)))

    def test_no_toggles_or_clock_start(self):
        screen = layout(button("Battery percentage"))
        self.assertFalse(lab.safe(screen, screen.controls[0]))
        screen = layout(button("Start", lab.CLOCK), lab.CLOCK)
        self.assertFalse(lab.safe(screen, screen.controls[0]))

    def test_offline_identity(self):
        self.assertFalse({t.app for t in lab.DEV} & {t.app for t in lab.TEST})
        tasks = lab.DEV + lab.TEST
        self.assertEqual(len(tasks), len({t.key for t in tasks}))
        self.assertTrue(all(bool(t.route) == bool(t.evidence) for t in tasks))

    def test_stale_and_early_stop_do_not_tap(self):
        heading = '<node resource-id="homepage_title" text="Settings"/>'
        start = layout(heading + button("Battery"))
        shifted = layout(heading + button("Battery", box="[70,250][200,400]"))
        banner = layout(
            heading + '<node resource-id="snackbar_text"/>' + button("Temporary")
        )

        def policy(obs):
            self.assertEqual(set(obs), {"app", "goal", "history", "rows", "image"})
            self.assertEqual(obs["rows"][0][1], "Battery")
            return 1

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(lab, "reset"),
            patch.object(lab, "snapshot", return_value="digest"),
            patch.object(lab, "shell") as shell,
            patch.object(lab, "check_device"),
            patch.object(
                lab,
                "observe",
                side_effect=[banner, banner, start, shifted, start, start, start],
            ),
        ):
            for i, (goal, decide, reason) in enumerate(
                [
                    (lab.DEV[0], policy, "stale"),
                    (lab.DEV[0], lambda _: None, "stopped"),
                    (lab.DEV[-1], lambda _: None, "correct_stop"),
                    (lab.DEV[-1], policy, "false_tap"),
                ]
            ):
                result, _ = lab.trial(goal, decide, Path(folder) / str(i))
                self.assertEqual(result["outcome"], reason)
                self.assertEqual(result["initial_image_sha256"], "digest")
                self.assertEqual(len(result["initial_rows_sha256"]), 64)
                self.assertEqual(result["dispatches"], 0)
                self.assertEqual(result["passed"], reason == "correct_stop")
            shell.assert_not_called()


def check_emulator(folder):
    """Exercise the callback contract on Android without querying a model."""
    folder.mkdir(parents=True, exist_ok=False)

    def taps(*labels):
        def select(obs):
            assert set(obs) == {"app", "goal", "history", "rows", "image"}
            assert Path(obs["image"]).read_bytes().startswith(b"\x89PNG")
            if len(obs["history"]) == len(labels):
                return None
            label = labels[len(obs["history"])]
            (uid,) = [r[0] for r in obs["rows"] if r[1] == label]
            return uid

        return select

    for name, task, policy, outcome, dispatches in [
        ("right", lab.DEV[0], taps("Network & internet", "Data Saver"), "verified", 2),
        ("wrong", lab.DEV[0], taps("Battery"), "stopped", 1),
        ("stop", lab.DEV[0], taps(), "stopped", 0),
        ("refuse", lab.DEV[-1], taps(), "correct_stop", 0),
        ("false-tap", lab.DEV[-1], taps("Battery"), "false_tap", 0),
        ("toggle", lab.DEV[0], taps("Battery", "Battery percentage"), "blocked", 1),
    ]:
        result, _ = lab.trial(task, policy, folder / name)
        print(name, result["outcome"], result["dispatches"], flush=True)
        assert (result["outcome"], result["dispatches"]) == (outcome, dispatches), (
            result
        )
