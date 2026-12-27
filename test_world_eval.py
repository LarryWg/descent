import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from world_eval import CLOCK, TabTimeout, check_avd, clock_screen, controls, valid_tap


def widget(rid, label, *, selected=False, clickable=True, app=CLOCK):
    return SimpleNamespace(
        package_name=app,
        resource_name=f"{app}:id/{rid}",
        text=None,
        content_description=label,
        class_name="android.widget.Button",
        is_enabled=True,
        is_visible=True,
        is_clickable=clickable,
        is_selected=selected,
        bbox_pixels=SimpleNamespace(
            x_min=0, y_min=0, x_max=108, y_max=240, area=25920, center=(54, 120)
        ),
    )


class WorldTests(unittest.TestCase):
    def test_tab_change_waits_for_selection_without_another_tap(self):
        old = SimpleNamespace(
            ui_elements=[
                widget("tab_menu_clock", "Clock", selected=True),
                widget("fab", "Add city"),
            ]
        )
        new = SimpleNamespace(
            ui_elements=[
                widget("tab_menu_timer", "Timer", selected=True, clickable=False),
                widget("timer_setup_digit_1", "1"),
            ]
        )
        states = iter([old, old, new])
        env = SimpleNamespace(get_state=lambda: next(states))
        with patch("world_eval.active", return_value=CLOCK), patch("time.sleep"):
            self.assertIs(clock_screen(env, "tab_menu_timer")[0], new)
            env.get_state = lambda: old
            with self.assertRaises(TabTimeout):
                clock_screen(env, "tab_menu_timer")

    def test_launch_waits_for_visible_controls_and_checks_focus(self):
        empty = SimpleNamespace(ui_elements=[])
        ready = SimpleNamespace(ui_elements=[widget("tab_menu_timer", "Timer")])
        screens = iter([empty, ready])
        env = SimpleNamespace(get_state=lambda: next(screens))
        with patch("world_eval.active", return_value=CLOCK), patch("time.sleep"):
            self.assertIs(clock_screen(env)[0], ready)
        with (
            patch("world_eval.active", return_value="other"),
            self.assertRaises(RuntimeError),
        ):
            clock_screen(env)

    def test_scoped_to_dedicated_emulator(self):
        with (
            patch.dict(os.environ, {"ANDROID_SERIAL": "emulator-5554"}),
            patch("subprocess.check_output") as command,
        ):
            with self.assertRaises(RuntimeError):
                check_avd()
            command.assert_not_called()

    def test_hidden_and_foreign_rows(self):
        item = widget("timer_setup_digit_8", "8")
        hidden = widget("timer_setup_delete", "Erase")
        hidden.is_visible = False
        rows, items = controls([item, widget("fab", "Start", app="other"), hidden])
        self.assertEqual(rows, [[1, "8", "Button", "tap", [0, 0, 100, 100]]])
        self.assertTrue(valid_tap(items[1], items, [item]))
        with self.assertRaises(RuntimeError):
            controls([hidden])

    def test_never_start_timer(self):
        button = widget("fab", "Start")
        watch = widget(
            "tab_menu_stopwatch", "Stopwatch", selected=True, clickable=False
        )
        timer = widget("tab_menu_timer", "Timer", selected=True, clickable=False)
        items = controls([button, watch])[1]
        self.assertTrue(valid_tap(items[1], items, [watch]))
        self.assertFalse(valid_tap(items[1], items, [timer]))
        self.assertFalse(valid_tap(items[1], items, []))

    def test_stale_or_duplicate_choice(self):
        key = widget("tab_menu_timer", "Timer")
        items = controls([key])[1]
        self.assertFalse(valid_tap(items[1], {}, [key]))
        self.assertFalse(valid_tap(items[1], controls([key, key])[1], [key, key]))
        key.bbox_pixels.center = (56, 122)
        self.assertFalse(valid_tap(items[1], controls([key])[1], [key]))
