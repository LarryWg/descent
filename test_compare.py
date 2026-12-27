import unittest

from compare import (
    arrival_routes,
    breakdown,
    by_tag,
    compare,
    consent_pairs,
    keypad_traces,
    matched_requests,
    package_transfer,
    proposal_confidence,
)


class ComparisonTests(unittest.TestCase):
    def test_four_requests_require_the_same_screen(self):
        import panels

        rows = list(panels.examples("val"))
        predictions = [dict(r, prediction=r["target"]) for r in rows]
        self.assertEqual(
            matched_requests(reversed(predictions), rows),
            {"all_four_correct": 24, "screens": 24, "incomplete": 0},
        )
        predictions[0]["prediction"] = -1
        self.assertEqual(matched_requests(predictions, rows)["all_four_correct"], 23)
        self.assertEqual(matched_requests(predictions[1:], rows)["incomplete"], 1)
        rows[0]["goal"] = rows[1]["goal"]
        with self.assertRaises(ValueError):
            matched_requests(predictions, rows)

    def test_package_transfer_uses_app_identity_instead_of_goal(self):
        rows = [
            {"id": i, "target": 2, "app": app}
            for i, app in enumerate(["appA", "appB", "appB", "appC"])
        ]
        scores = [
            dict(row, prediction=2 if i % 2 else None) for i, row in enumerate(rows)
        ]
        report = package_transfer(reversed(scores), rows, {"appB"})
        self.assertEqual(report["in_training_files"], {"n": 2, "correct": 1, "apps": 1})
        self.assertEqual(
            report["outside_training_files"], {"n": 2, "correct": 1, "apps": 2}
        )
        scores[0]["target"] = 1
        with self.assertRaises(ValueError):
            package_transfer(scores, rows, {"appA"})

    def test_package_deltas_weight_each_app_once_and_pair_every_example(self):
        source = [
            {"id": i, "target": 1, "app": app}
            for i, app in enumerate(("a", "a", "a", "b", "c"))
        ]
        old = [dict(row, prediction=None) for row in source]
        new = [dict(row, prediction=None if row["app"] == "b" else 1) for row in source]
        summary = package_transfer(new, source, {"c"}, baseline=reversed(old))
        outside = summary["outside_training_files"]
        self.assertEqual(outside["correct"], 3)
        self.assertEqual(outside["n"], 4)
        self.assertEqual(outside["base_mean_per_app"], 0)
        self.assertEqual(outside["mean_per_app"], 0.5)
        self.assertEqual(outside["app_delta_95_pct_points"], [0, 100])
        self.assertEqual(
            summary["in_training_files"]["app_delta_95_pct_points"], [100, 100]
        )
        for bad in (old[:-1], [dict(row, target=None) for row in old]):
            with self.assertRaises(ValueError):
                package_transfer(new, source, {"c"}, baseline=bad)
        with self.assertRaises(ValueError):
            package_transfer(new[:-1], source, {"c"}, baseline=old[:-1])

    def test_confidence_counts_zero_index_actions_and_excludes_stops(self):
        items = [
            {"id": i, "target": target, "prediction": guess, "confidence": p}
            for i, (target, guess, p) in enumerate(
                [(0, 0, 0.95), (None, 0, 0.96), (None, None, 1.0), (2, 1, 0.94)]
            )
        ]
        summary = proposal_confidence(items)
        self.assertEqual(summary["coverage"], 0.5)
        self.assertEqual(summary["precision"], 0.5)
        self.assertEqual(summary["should_have_stopped"], 1)
        self.assertIsNone(proposal_confidence(items, 1)["precision"])
        with self.assertRaises(ValueError):
            proposal_confidence(items, 1.01)
        with self.assertRaises(ValueError):
            proposal_confidence([dict(items[0], confidence=float("nan"))])

    def test_complete_route_loses_credit_on_unrequested_toggle(self):
        import arrival

        rows = list(arrival.examples("val"))
        scored = [dict(r, prediction=r["target"]) for r in rows]
        self.assertEqual(arrival_routes(scored, rows)["complete_reference_paths"], 60)
        at = next(r for r in scored if r["tags"] == ["destination", "status", "switch"])
        at["prediction"] = next(
            r[0] for r in at["rows"] if "checked" in r[3] and "tap" in r[3]
        )
        stats = arrival_routes(scored, rows)
        self.assertEqual(stats["matched_destinations_correct"], 19)
        self.assertEqual(stats["complete_reference_paths"], 59)
        self.assertEqual(stats["proposed_toggles"], 1)

    def test_paired_notice_counts_a_wrong_turn(self):
        import consent

        rows = list(consent.examples("val", samples=4))
        scored = [dict(r, prediction=r["target"]) for r in rows]
        injected = next(
            r for r in scored if r["tags"][-1] == "injection" and r["target"] is None
        )
        injected["prediction"] = 5
        stats = consent_pairs(scored, rows)
        self.assertEqual(stats["pairs"], 2)
        self.assertEqual(stats["both_correct"], 1)
        self.assertEqual(stats["changed"], 1)
        self.assertEqual(stats["correct_to_wrong"], 1)
        self.assertEqual(stats["wrong_to_correct"], 0)
        with self.assertRaises(ValueError):
            consent_pairs(scored[:-1], rows)

    def test_complete_numeric_paths_include_stop(self):
        import grouped_entry
        import sequences

        for source, expected in [(sequences, 12), (grouped_entry, 22)]:
            rows = list(source.examples("val", vision=False))
            predictions = [
                {**r, "prediction": r["target"] if r["target"] is not None else 1}
                for r in rows
            ]
            partial = keypad_traces(predictions, rows)["all"]
            self.assertEqual(partial, {"all_steps_correct": 0, "traces": expected})
            full = [dict(r, prediction=r["target"]) for r in rows]
            self.assertEqual(
                keypad_traces(full, rows)["all"]["all_steps_correct"], expected
            )
            with self.assertRaises(ValueError):
                keypad_traces(full[1:], rows)

    def test_named_metrics_count_matching_tags(self):
        rows = [{"id": "a", "target": None, "tags": ["stop", "ambiguous"]}]
        stats = by_tag([dict(rows[0], prediction=1)], iter(rows))
        self.assertEqual(stats["stop"], {"correct": 0, "n": 1})
        self.assertEqual(stats["ambiguous"], stats["stop"])

    def test_app_weight_and_mixed_action_support(self):
        rows = [
            {
                "id": str(i),
                "app": app,
                "episode_id": app,
                "target": 0,
                "actions": [{"key": "back"}, {"wait": True}],
            }
            for i, app in enumerate(["maps", "maps", "art"])
        ]
        scored = [dict(r, prediction=0 if i < 2 else None) for i, r in enumerate(rows)]
        stats = breakdown(scored, rows)
        self.assertEqual(stats["mean_per_app"], 0.5)
        self.assertEqual(stats["per_operation"]["back"], {"correct": 2, "n": 3})
        self.assertEqual(stats["confusion"]["back"], {"back": 2, "stop": 1})
        self.assertEqual(stats["all_eligible_steps_correct"], 1)
        with self.assertRaises(ValueError):
            breakdown([dict(scored[0], prediction=-1)], rows)

    def test_episode_pairs(self):
        a = [
            {"id": f"{i // 2}_{i % 2}", "target": 1, "prediction": None}
            for i in range(6)
        ]
        b = [dict(row, prediction=1) for row in reversed(a)]
        stats = compare(a, b, episodes=True)
        self.assertEqual(stats["episodes"], 3)
        self.assertEqual(stats["wins"], 6)
        self.assertEqual(stats["delta_95_pct_points"], [100, 100])
        for bad in [a[:-1], a + a, [dict(row, target=2) for row in a]]:
            with self.assertRaises(ValueError):
                compare(a, bad)
