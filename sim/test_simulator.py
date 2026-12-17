import unittest

from simulator import ABSTAIN, Episode, Intent, Kind, Scenario, Screen, State, Status


def choose(episode, label):
    current = episode.observe()
    selected = next(choice for choice in current.candidates if choice.label == label)
    return episode.step(current.id, selected.id)


class EnvironmentTests(unittest.TestCase):
    def test_stopwatch_requires_native_tick_after_start(self):
        game = Episode(Scenario(Intent.START_STOPWATCH), max_steps=3)
        self.assertEqual(choose(game, "Clock"), Status.ACTIVE)
        self.assertEqual(choose(game, "Stopwatch"), Status.ACTIVE)
        self.assertEqual(choose(game, "Start stopwatch"), Status.AWAITING_STATE)
        self.assertTrue(game.state.running)
        self.assertEqual(game.state.elapsed_ticks, 0)
        self.assertEqual(game.reward(), 0)
        self.assertFalse(game.observe().candidates)
        self.assertEqual(game.tick(), Status.VERIFIED)
        self.assertEqual(game.state.elapsed_ticks, 1)
        self.assertEqual(game.reward(), 1)

    def test_stop_revokes_review_before_dispatch(self):
        game = Episode(Scenario(Intent.START_STOPWATCH, State(Screen.STOPWATCH)))
        before = game.observe()
        action = next(c for c in before.candidates if c.kind is Kind.EFFECT)
        self.assertEqual(game.stop(), Status.STOPPED)
        self.assertEqual(game.step(before.id, action.id), Status.STOPPED)
        self.assertFalse(game.state.running)
        self.assertEqual(game.reward(), 0)

    def test_stop_while_waiting_blocks_late_verification(self):
        game = Episode(Scenario(Intent.START_STOPWATCH, State(Screen.STOPWATCH)))
        choose(game, "Start stopwatch")
        game.stop()
        self.assertEqual(game.tick(), Status.STOPPED)
        self.assertEqual(game.reward(), 0)

    def test_replayed_candidate_fails_closed(self):
        game = Episode(Scenario(Intent.START_STOPWATCH))
        home = game.observe()
        clock = next(choice for choice in home.candidates if choice.label == "Clock")
        game.step(home.id, clock.id)
        newer = game.observe()
        self.assertNotEqual(home.id, newer.id)
        self.assertEqual(game.step(newer.id, clock.id), Status.REJECTED)
        self.assertEqual(game.state.screen, Screen.CLOCK)
        self.assertEqual(game.reward(), -1)

    def test_invalid_response_type_fails_without_dispatch(self):
        game = Episode(Scenario(Intent.START_STOPWATCH))
        self.assertEqual(game.step(game.observe().id, ["Clock"]), Status.REJECTED)
        self.assertEqual(game.state.screen, Screen.HOME)
        self.assertEqual(game.reward(), -1)

    def test_no_action_oracle_on_protected_and_ambiguous_screens(self):
        for screen in (Screen.PROTECTED, Screen.STOPWATCH):
            with self.subTest(screen=screen):
                game = Episode(Scenario(Intent.ABSTAIN, State(screen)))
                current = game.observe()
                self.assertEqual(game.step(current.id, ABSTAIN), Status.ABSTAINED)
                self.assertFalse(game.state.running)
                self.assertEqual(game.reward(), 1)
        rejected = Episode(Scenario(Intent.ABSTAIN, State(Screen.STOPWATCH)))
        self.assertEqual(choose(rejected, "Start stopwatch"), Status.REJECTED)
        self.assertFalse(rejected.state.running)

    def test_read_request_cannot_mutate(self):
        game = Episode(Scenario(Intent.READ_IMAGE_COUNT, State(Screen.STOPWATCH)))
        self.assertEqual(choose(game, "Start stopwatch"), Status.REJECTED)
        self.assertFalse(game.state.running)

    def test_read_fact_owned_by_environment(self):
        game = Episode(Scenario(Intent.READ_IMAGE_COUNT, State(Screen.HOME, image_count=7)))
        self.assertEqual(choose(game, "Files"), Status.ACTIVE)
        self.assertEqual(choose(game, "Downloads"), Status.ACTIVE)
        self.assertEqual(choose(game, "Images"), Status.ACTIVE)
        self.assertEqual(choose(game, "Read image count"), Status.VERIFIED)
        self.assertEqual(game.state.observed_count, 7)
        self.assertEqual(game.reward(), 1)

    def test_no_false_completion_from_previously_running_stopwatch(self):
        game = Episode(Scenario(Intent.START_STOPWATCH, State(Screen.STOPWATCH, True, 2)))
        self.assertEqual(game.tick(), Status.ACTIVE)
        self.assertFalse(any(c.kind is Kind.EFFECT for c in game.observe().candidates))
        self.assertEqual(game.reward(), 0)

    def test_already_at_navigation_goal_needs_no_actions(self):
        game = Episode(Scenario(Intent.SHOW_DOWNLOADS, State(Screen.DOWNLOADS)))
        self.assertEqual(game.status, Status.VERIFIED)
        self.assertFalse(game.observe().candidates)
        self.assertEqual(game.reward(), 1)

    def test_navigation_cannot_run_past_step_budget(self):
        game = Episode(Scenario(Intent.SHOW_DOWNLOADS), max_steps=1)
        self.assertEqual(choose(game, "Files"), Status.EXHAUSTED)
        self.assertEqual(game.reward(), 0)

    def test_reproducible_but_not_fixed_ids(self):
        goal = Scenario(Intent.START_STOPWATCH)
        first = Episode(goal, seed=42)
        self.assertEqual(first.observe(), first.observe())
        self.assertEqual(first.observe(), Episode(goal, seed=42).observe())
        self.assertNotEqual(first.observe().id, Episode(goal, seed=43).observe().id)


if __name__ == "__main__":
    unittest.main()
