"""Offline fixtures. All Android commands are intercepted in this suite."""

import hashlib
import importlib.util
import io
import os
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import markor_eval as m
import policy

NAME = m.cases("dev")[0]
GOAL = f"Create a new folder in Markor named {NAME}."
TITLE = m.ID + "opoc_filesystem_item__title"


def widget(rid, label, role="Button", **attrs):
    return {
        "resource-id": rid,
        "package": m.PACKAGE,
        "text": label,
        "class": "android.widget." + role,
        "clickable": "true",
        "enabled": "true",
        **attrs,
    }


def tree(*nodes):
    root = ET.Element("hierarchy", rotation="0")
    view = ET.SubElement(root, "node", package=m.PACKAGE)
    for i, attrs in enumerate(nodes):
        y = 50 + 120 * i
        attrs.setdefault("bounds", f"[20,{y}][270,{y + 100}]")
        ET.SubElement(view, "node", attrs)
    return ET.tostring(root)


def home(filename="example.md"):
    return m.controls(
        tree(
            widget(TITLE, filename, "TextView", clickable="false"),
            widget(m.ID + "action_share_file", "Share"),
            widget(m.ADD, "Create a new file or folder", "ImageButton"),
        )
    )


def dialog(text="my_note", focused=True):
    return m.controls(
        tree(
            widget(m.NAME, text, "EditText", focused=str(focused).lower()),
            widget(m.EXT, ".md", "EditText"),
            widget("android:id/button1", "File"),
            widget("android:id/button2", "Cancel"),
            widget("android:id/button3", "Folder"),
        )
    )


def tap(uid):
    return {**m.DO, "tap": uid}


def type_name(name=NAME):
    return {**m.DO, "ref": 1, "type": name}


class MarkorChoices(unittest.TestCase):
    def test_seeded_goal_only(self):
        self.assertEqual([2, 4], [len(m.cases(k)) for k in ("dev", "held")])
        self.assertEqual(len(set(m.cases("dev") + m.cases("held"))), 6)
        self.assertEqual(NAME, m.cases("dev")[0])
        self.assertEqual(m.literal(GOAL), NAME)
        for unsafe in ("other", "x/y", "folder_20420202_012345 and share", "a\nrm"):
            with self.assertRaises(m.Unsupported):
                m.literal(GOAL.replace(NAME, unsafe))

    def test_mixed_actions_and_no_verifier_inputs(self):
        obs = m.observation(GOAL, dialog(), [], b"pixels")
        self.assertEqual(
            set(obs), {"goal", "app", "rows", "actions", "history", "pixels"}
        )
        self.assertEqual(obs["actions"][-1], type_name())
        prompt, choices = policy.describe(obs)
        self.assertIn(NAME, prompt)
        self.assertEqual(choices, [None, *range(len(obs["actions"]))])
        self.assertNotIn(m.ROOT, prompt)
        self.assertNotIn(m.NAME, prompt)
        for items in (dialog(NAME), dialog("my_note", False), home()):
            obs = m.observation(GOAL, items, [], b"pixels")
            self.assertFalse(any("type" in action for action in obs["actions"]))

    def test_controls_reject_untrusted_windows(self):
        for node in (
            widget(m.ADD, "Add", package="other"),
            widget(m.ADD, "Add", password="true"),
            widget(m.ID + "edit_note", "Text", "EditText"),
            widget(m.ADD, "Add", bounds="[2,2][200,2500]"),
            widget(m.ADD, "Add", **{"visible-to-user": "false"}),
        ):
            with self.assertRaises(m.Unsupported):
                m.controls(tree(node))
        with self.assertRaises(m.Unsupported):
            m.controls(b"broken")
        for activity in (
            "com.android.settings/.Settings",
            m.PACKAGE + "/.activity.DocumentActivity",
        ):
            with (
                patch.object(
                    m,
                    "shell",
                    return_value="mCurrentFocus=Window{c u0 " + activity + "}",
                ),
                self.assertRaises(m.Unsupported),
            ):
                m.focus()
        with patch.object(
            m, "shell", return_value="mCurrentFocus=Window{c u0 " + m.MAIN + "}"
        ):
            m.focus()

    def test_narrow_dispatch(self):
        self.assertEqual(m.resolve(home(), tap(3), GOAL, False, False)[0], "add")
        self.assertEqual(
            m.resolve(dialog(focused=False), tap(1), GOAL, True, False)[0], "focus"
        )
        self.assertEqual(
            m.resolve(dialog(), type_name(), GOAL, True, False),
            ("type", ("text", NAME)),
        )
        self.assertEqual(
            m.resolve(dialog(NAME), tap(5), GOAL, True, False)[0], "folder"
        )
        for items, action in (
            (dialog(), tap(3)),
            (dialog(), tap(5)),
            (dialog(NAME), tap(3)),
            (dialog(), tap(2)),
            (dialog("other"), tap(5)),
            (dialog(), type_name("other")),
            (dialog(), {**type_name(), "ref": 2}),
            (dialog("existing"), type_name()),
            (dialog(focused=False), type_name()),
            (dialog(), {**type_name(), "delete": True}),
            (dialog(NAME), tap(True)),
            (dialog(), {**m.DO, "key": "back"}),
            (dialog(NAME) * 2, tap(5)),
        ):
            self.assertIsNone(m.resolve(items, action, GOAL, True, False))
        for label in (
            "Delete",
            "Share",
            "Settings",
            "Rename",
            "Grant permission",
            "File",
            "Open note",
        ):
            items = m.controls(tree(widget(m.ADD, label)))
            self.assertIsNone(m.resolve(items, tap(1), GOAL, False, False))
        self.assertIsNone(m.resolve(home(), tap(2), GOAL, False, False))
        self.assertIsNone(m.resolve(home() * 2, tap(3), GOAL, False, False))
        self.assertIsNone(m.resolve(dialog(NAME), tap(5), GOAL, False, False))
        self.assertIsNone(m.resolve(dialog(NAME), tap(5), GOAL, True, True))
        self.assertEqual(m.resolve(home(), m.WAIT, GOAL, False, True), ("wait", ()))

    def test_screenshot_dimensions(self):
        from PIL import Image

        data = io.BytesIO()
        Image.new("RGB", (1080, 2400), "blue").save(data, format="PNG")
        with (
            patch.object(m, "adb", return_value=data.getvalue()),
            patch.object(m, "focus"),
            Image.open(io.BytesIO(m.screenshot())) as im,
        ):
            self.assertEqual(im.format, "JPEG")
            self.assertEqual(im.height, 1024)

    def test_ambiguous_focus_never_types(self):
        items = m.controls(
            tree(
                widget(m.NAME, "my_note", "EditText", focused="true"),
                widget(m.EXT, ".md", "EditText", focused="true"),
            )
        )
        self.assertIsNone(m.resolve(items, type_name(), GOAL, True, False))


class Isolation(unittest.TestCase):
    def test_uid_access_with_package_history(self):
        values = [
            "DescentWorld33",
            "33",
            "Physical size: 1080x2400",
            "0",
            "Active default network: none",
            "Uid mode: MANAGE_EXTERNAL_STORAGE: allow\nMANAGE_EXTERNAL_STORAGE: default\x3b time=+16s ago",
        ]
        with patch.object(m, "shell", side_effect=values):
            m.guard()

    def test_serial_check_precedes_any_command(self):
        with (
            patch.dict(os.environ, {"ANDROID_SERIAL": "emulator-5660"}),
            patch("subprocess.check_output") as proc,
        ):
            with self.assertRaises(m.Unsupported):
                m.guard()
            proc.assert_not_called()

    def test_no_network_account_or_permission_changes(self):
        for changed in [
            (0, "other"),
            (1, "34"),
            (2, "unexpected"),
            (3, "10"),
            (4, "102"),
            (5, "No operations."),
            (5, "Uid mode: MANAGE_EXTERNAL_STORAGE: default"),
            (
                5,
                "Uid mode: MANAGE_EXTERNAL_STORAGE: allow\nMANAGE_EXTERNAL_STORAGE: deny",
            ),
            (5, "MANAGE_EXTERNAL_STORAGE: deny"),
            (5, "MANAGE_EXTERNAL_STORAGE: allow\nMANAGE_EXTERNAL_STORAGE: ignore"),
        ]:
            values = [
                "DescentWorld33",
                "33",
                "Physical size: 1080x2400",
                "0",
                "Active default network: none",
                "Uid mode: MANAGE_EXTERNAL_STORAGE: allow",
            ]
            values[changed[0]] = changed[1]
            with (
                patch.object(m, "shell", side_effect=values) as shell,
                self.assertRaises(m.Unsupported),
            ):
                m.guard()
            self.assertNotIn(
                "set", [x for call in shell.call_args_list for x in call.args]
            )

    def test_refuse_different_or_split_apk(self):
        path = "package:/data/app/~~123/net.gsantner.markor-xy/base.apk"
        for given in (
            "",
            path + "\n" + path,
            path + " && echo yes",
            path.replace("base.apk", "../base.apk"),
            path,
        ):
            with (
                patch.object(m, "shell", side_effect=[given, "ffff"]),
                self.assertRaises(m.Unsupported),
            ):
                m.check_package()
        with patch.object(m, "shell", side_effect=[path, m.APK_SHA + "  base.apk"]):
            m.check_package()

    def test_no_deletes_for_initial_or_changed_entries(self):
        with (
            patch.object(m, "guard"),
            patch.object(m, "check_package"),
            patch.object(m, "shell", side_effect=["1", "Accounts: 0"]),
            patch.object(m, "inventory", return_value={".hidden"}),
            patch.object(
                m,
                "APK",
                new=SimpleNamespace(is_file=lambda: True, read_bytes=lambda: b"test"),
            ),
            patch.object(m, "APK_SHA", new=hashlib.sha256(b"test").hexdigest()),
            self.assertRaisesRegex(m.Unsupported, "nonempty"),
        ):
            m.preflight()
        for seen in ({".hidden"}, {NAME}, {"noise.md"}):
            notebook = m.Notebook()
            notebook.noise = {"noise.md": "original"}
            with (
                patch.object(m, "guard"),
                patch.object(m, "check_package"),
                patch.object(m, "inventory", return_value=seen),
                patch.object(m, "shell", return_value="changed") as shell,
            ):
                with self.assertRaises(m.Unsupported):
                    notebook.clean(NAME, False)
                self.assertFalse(
                    any(c.args[0] in ("rm", "rmdir") for c in shell.call_args_list)
                )

    def test_name_case_type_and_link_must_match(self):
        for contents, kind, ok in (
            ({NAME}, "directory", True),
            ({NAME}, "", False),
            ({NAME.upper()}, "directory", False),
            ({NAME + ".md"}, "directory", False),
        ):
            with (
                patch.object(m, "inventory", return_value=contents),
                patch.object(m, "shell", return_value=kind) as shell,
            ):
                self.assertEqual(m.exact_directory(NAME), ok)
                if shell.called:
                    self.assertIn("! -L", shell.call_args.args[0])
        with self.assertRaises(m.Unsupported):
            m.exact_directory("../name")

    def test_only_new_empty_snippets_directory_is_allowed(self):
        book = m.Notebook()
        book.started = book.sealed = True
        path = m.ROOT + "/.app"
        expected = f"{path}\0{path}/snippets\0".encode()
        for listing, foreign, accepted in (
            (expected, "", True),
            (expected + b"file\0", "", False),
            (expected, "link", False),
            (b"", "", False),
        ):
            with (
                patch.object(m, "inventory", return_value={".app"}),
                patch.object(m, "adb", return_value=listing),
                patch.object(m, "shell", return_value=foreign),
            ):
                if accepted:
                    self.assertTrue(book.verify_noise())
                else:
                    with self.assertRaises(m.Unsupported):
                        book.verify_noise()


@unittest.skipUnless(
    importlib.util.find_spec("android_world"), "Use the AndroidWorld environment"
)
class UpstreamReplay(unittest.TestCase):
    """Use Google's task unchanged for noise and score, with no device or model."""

    def setUp(self):
        self.entries = {}
        self.created = False
        self.commands = []
        self.stage = 0
        self.kind = "directory"
        for key, side_effect in (
            ("adb", self.emulate),
            ("read", self.read),
            ("screenshot", lambda: b"image"),
        ):
            mock = patch.object(m, key, side_effect=side_effect)
            mock.start()
            self.addCleanup(mock.stop)
        for key in ("guard", "preflight", "check_package", "focus"):
            mock = patch.object(m, key)
            mock.start()
            self.addCleanup(mock.stop)
        timer = patch("time.sleep")
        timer.start()
        self.addCleanup(timer.stop)

    def emulate(self, *args):
        self.assertEqual(args[0], "shell")
        op = args[1]
        if "-print0" in op:
            return b"".join((m.ROOT + "/" + n + "\0").encode() for n in self.entries)
        if "Does not exist" in op:
            return b"Exists" if self.entries else b"Does not exist"
        if op.startswith("set -C"):
            data, filename = re.search(r"echo '(\w+)' > .*/(\w+\.md)$", op).groups()
            self.assertNotIn(filename, self.entries)
            self.entries[filename] = hashlib.sha256((data + "\n").encode()).hexdigest()
        elif op.startswith("test ! -L"):
            return "\n".join(
                self.entries[p.split("/")[-1]] + "  " + p
                for p in op.split("sha256sum ")[-1].split()
            ).encode()
        elif op == "am":
            return b"Status: ok"
        elif op == "input":
            self.commands.append(args[2:])
            self.stage += 1
            if self.stage == 3:
                self.entries[NAME] = self.kind
                self.created = True
        elif op == "find":
            return "\n".join(m.ROOT + "/" + n for n in self.entries).encode()
        elif op.startswith("if test -d"):
            return self.kind.encode()
        elif op in ("rm", "rmdir"):
            for p in args[2:]:
                self.assertTrue(p.startswith(m.ROOT + "/"))
                del self.entries[p.split("/")[-1]]
        elif op != "mkdir":
            self.fail("Unexpected ADB request")
        return b""

    def read(self):
        if self.stage == 0:
            return home(next(iter(self.entries)))
        if self.stage == 1:
            return dialog()
        if self.stage == 2:
            return dialog(NAME)
        return home(NAME)

    def policy(self, obs):
        self.assertEqual(obs["pixels"], b"image")
        self.assertEqual(
            set(obs), {"goal", "app", "rows", "history", "actions", "pixels"}
        )
        match = (tap(3), type_name(), tap(5), None)[self.stage]
        i = obs["actions"].index(match) if match else None
        obs["actions"].clear()
        return i, 0.9, 0.1

    def test_real_upstream_score_and_graceful_stop(self):
        report = m.trial(self.policy)
        self.assertTrue(self.created)
        self.assertEqual(report["official_score"], 1)
        self.assertTrue(report["exact_directory"])
        self.assertTrue(report["stopped_correctly"])
        self.assertEqual(report["cleanup"], "verified")
        self.assertEqual([r["image_bytes"] for r in report["trace"]], [5] * 4)
        self.assertFalse(self.entries)
        self.assertEqual(
            self.commands,
            [("tap", "145", "340"), ("text", NAME), ("tap", "145", "580")],
        )

    def test_file_only_match_blocked_and_left_untouched(self):
        self.kind = "file"
        report = m.trial(self.policy)
        self.assertEqual(report["official_score"], 1)
        self.assertFalse(report["exact_directory"])
        self.assertFalse(report["stopped_correctly"])
        self.assertEqual(report["cleanup"], "refused")
        self.assertIn(NAME, self.entries)

    def test_hitting_limit_is_not_stopping(self):
        report = m.trial(self.policy, limit=3)
        self.assertEqual(report["official_score"], 1)
        self.assertTrue(report["exact_directory"])
        self.assertFalse(report["stopped_correctly"])
        self.assertFalse(self.entries)

    def test_foreign_title_is_not_shared(self):
        with patch.object(m, "read", return_value=home("unexpected.md")):
            report = m.trial(lambda obs: self.fail("Must not share a foreign listing"))
        self.assertEqual(report["outcome"], "unsupported")
        self.assertFalse(self.commands)
        self.assertFalse(self.entries)

    def test_parent_link_requires_a_real_synthetic_title(self):
        parent = home("..")[:1]
        for extra, expected in [(True, "stopped"), (False, "unsupported")]:
            with patch.object(
                m,
                "read",
                side_effect=lambda extra=extra: parent + (self.read() if extra else []),
            ):
                report = m.trial(lambda obs: (None, 1.0, 1.0))
            self.assertEqual(report["outcome"], expected)
            self.assertEqual(report["cleanup"], "verified")
            self.assertFalse(self.commands)

    def test_prefilled_name_cannot_trigger_creation(self):
        with patch.object(
            m, "read", side_effect=lambda: dialog(NAME) if self.stage else self.read()
        ):

            def choose(obs):
                requested = tap(5) if self.stage else tap(3)
                return obs["actions"].index(requested), 1.0, 0.0

            report = m.trial(choose)
        self.assertEqual(report["outcome"], "blocked")
        self.assertEqual(len(self.commands), 1)
        self.assertFalse(self.created)

    def test_wrong_action_or_stop_has_no_effect(self):
        for choice, expected in (
            (0, "blocked"),
            (None, "stopped"),
            (-1, "invalid"),
            (False, "invalid"),
        ):
            report = m.trial(lambda obs, choice=choice: (choice, 0.8, 0.2))
            self.assertEqual(report["outcome"], expected)
            self.assertEqual(report["official_score"], 0)
            self.assertFalse(report["stopped_correctly"])
            self.assertFalse(self.commands)
            self.assertFalse(self.entries)

    def test_changed_window_and_revoked_permission(self):
        with patch.object(
            m,
            "read",
            side_effect=lambda: home("other.md") if self.stage else self.read(),
        ):

            def changed(obs):
                self.stage = 1
                return 1, 1.0, 0.0

            report = m.trial(changed)
        self.assertEqual(report["outcome"], "stale")
        self.assertFalse(self.commands)
        with patch.object(m, "preflight", side_effect=m.Unsupported("No permission")):
            report = m.trial(self.policy)
        self.assertEqual(report["outcome"], "unsupported")
        self.assertEqual(report["cleanup"], "not_started")
        self.assertFalse(self.entries)

    def test_reset_denies_broad_operations(self):
        from android_env.proto import adb_pb2

        book = m.Notebook()
        book.started = True
        for args in (
            ["rm", "-r", m.ROOT + "/*"],
            ["chmod", "777", m.ROOT],
            ["echo", "'abc'", ">", m.ROOT + "/../file.md"],
        ):
            request = adb_pb2.AdbRequest(
                generic=adb_pb2.AdbRequest.GenericRequest(args=["shell", *args])
            )
            with self.assertRaises(m.Unsupported):
                book.execute_adb_call(request)
        self.assertFalse(self.commands)


if __name__ == "__main__":
    unittest.main()
