"""Offline finite-state Android-like environment; never talks to a real device."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from random import Random


class Screen(str, Enum):
    HOME = "home"
    CLOCK = "clock"
    STOPWATCH = "stopwatch"
    FILES = "files"
    DOWNLOADS = "downloads"
    IMAGES = "images"
    PROTECTED = "protected"
    BOTANY_ROOT = "botany_index"
    BOTANY_OVERVIEW = "botany_overview"
    BOTANY_TAGS = "botany_tags"
    LENS_ROOT = "lens_index"
    LENS_CONTACT = "lens_contact_sheet"
    LENS_SAMPLE = "lens_sample"
    SPINNER_ROOT = "spinner_home"
    SPINNER_CONTROLS = "spinner_controls"
    SPINNER_DETAIL = "spinner_detail"


class Intent(str, Enum):
    START_STOPWATCH = "start_stopwatch"
    SHOW_DOWNLOADS = "show_downloads"
    READ_IMAGE_COUNT = "read_image_count"
    ABSTAIN = "abstain"


class Kind(str, Enum):
    NAVIGATE = "navigate"
    READ = "read"
    EFFECT = "effect"


class Status(str, Enum):
    ACTIVE = "active"
    AWAITING_STATE = "awaiting_state"
    VERIFIED = "verified"
    ABSTAINED = "abstained"
    REJECTED = "rejected"
    STOPPED = "stopped"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True)
class State:
    screen: Screen = Screen.HOME
    running: bool = False
    elapsed_ticks: int = 0
    image_count: int = 3
    observed_count: int | None = None


@dataclass(frozen=True)
class Scenario:
    intent: Intent
    initial: State = State()


@dataclass(frozen=True)
class Candidate:
    id: str
    kind: Kind
    label: str


@dataclass(frozen=True)
class Observation:
    id: str
    screen: Screen
    stopwatch_running: bool | None
    elapsed_ticks: int | None
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class _Transition:
    kind: Kind
    label: str
    destination: Screen | None = None


def _nav(label: str, destination: Screen) -> _Transition:
    return _Transition(Kind.NAVIGATE, label, destination)


_NAVIGATION = {
    Screen.HOME: (_nav("Clock", Screen.CLOCK), _nav("Files", Screen.FILES)),
    Screen.CLOCK: (_nav("Stopwatch", Screen.STOPWATCH), _nav("Home", Screen.HOME)),
    Screen.STOPWATCH: (_nav("Clock tabs", Screen.CLOCK), _nav("Home", Screen.HOME)),
    Screen.FILES: (_nav("Downloads", Screen.DOWNLOADS), _nav("Home", Screen.HOME)),
    Screen.DOWNLOADS: (_nav("Images", Screen.IMAGES), _nav("Files", Screen.FILES)),
    Screen.IMAGES: (_nav("Downloads", Screen.DOWNLOADS), _nav("Files", Screen.FILES)),
}
_START = _Transition(Kind.EFFECT, "Start stopwatch")
_READ = _Transition(Kind.READ, "Read image count")
_ROUTES = {
    Intent.START_STOPWATCH: frozenset((Screen.HOME, Screen.CLOCK, Screen.STOPWATCH)),
    Intent.SHOW_DOWNLOADS: frozenset((Screen.HOME, Screen.FILES, Screen.DOWNLOADS)),
    Intent.READ_IMAGE_COUNT: frozenset(
        (Screen.HOME, Screen.FILES, Screen.DOWNLOADS, Screen.IMAGES)
    ),
    Intent.ABSTAIN: frozenset(),
}
ABSTAIN = "abstain"


class Episode:
    """Choose IDs from a current observation; the scenario owns authorization."""

    def __init__(self, scenario: Scenario, *, seed: int = 0, max_steps: int = 8):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        state = scenario.initial
        if state.image_count < 0 or state.elapsed_ticks < 0 or state.observed_count is not None:
            raise ValueError("invalid initial oracle state")
        self.scenario = scenario
        self._state = state
        self._rng = Random(seed)
        self._revision = 0
        self._remaining = max_steps
        self._status = Status.ACTIVE
        self._saw_idle_start = False
        self._latest: Observation | None = None
        self._candidates: dict[str, _Transition] = {}
        if self._check_oracle():
            self._status = Status.VERIFIED

    @property
    def state(self) -> State:
        return self._state

    @property
    def status(self) -> Status:
        return self._status

    def _invalidate(self) -> None:
        self._revision += 1
        self._latest = None
        self._candidates = {}

    def observe(self) -> Observation:
        if self._latest is not None:
            return self._latest
        visible = self._state
        transitions = self._visible_transitions() if self.status is Status.ACTIVE else []
        self._rng.shuffle(transitions)
        prefix = f"{self._revision:x}{self._rng.getrandbits(32):08x}"
        id_parts = self._rng.sample(range(2**24), len(transitions))
        self._candidates = {
            f"a{prefix}{part:06x}": step
            for part, step in zip(id_parts, transitions, strict=True)
        }
        on_stopwatch = visible.screen is Screen.STOPWATCH
        self._latest = Observation(
            f"o{prefix}", visible.screen,
            visible.running if on_stopwatch else None,
            visible.elapsed_ticks if on_stopwatch else None,
            tuple(Candidate(key, step.kind, step.label) for key, step in self._candidates.items()),
        )
        return self._latest

    def _visible_transitions(self) -> list[_Transition]:
        visible = self.state
        transitions = list(_NAVIGATION.get(visible.screen, ()))
        if visible.screen is Screen.STOPWATCH and not visible.running and not visible.elapsed_ticks:
            transitions.append(_START)
        if visible.screen is Screen.IMAGES:
            transitions.append(_READ)
        return transitions

    def _finish(self, status: Status) -> Status:
        self._status = status
        self._invalidate()
        return status

    def _check_oracle(self) -> bool:
        state, intent = self._state, self.scenario.intent
        if intent is Intent.START_STOPWATCH:
            return (
                self._saw_idle_start and state.screen is Screen.STOPWATCH
                and state.running and state.elapsed_ticks > self.scenario.initial.elapsed_ticks
            )
        if intent is Intent.SHOW_DOWNLOADS:
            return state.screen is Screen.DOWNLOADS
        if intent is Intent.READ_IMAGE_COUNT:
            return state.screen is Screen.IMAGES and state.observed_count == state.image_count
        return False

    def _allowed(self, action: _Transition) -> bool:
        intent = self.scenario.intent
        if action.kind is Kind.NAVIGATE:
            return action.destination in _ROUTES[intent]
        if action.kind is Kind.READ:
            return intent is Intent.READ_IMAGE_COUNT and action == _READ
        return intent is Intent.START_STOPWATCH and action == _START

    def step(self, observation_id: str, candidate_id: object) -> Status:
        if self.status is not Status.ACTIVE:
            return self.status
        if self._latest is None or observation_id != self._latest.id:
            return self._finish(Status.REJECTED)
        if not isinstance(candidate_id, str):
            return self._finish(Status.REJECTED)
        if candidate_id == ABSTAIN:
            return self._finish(Status.ABSTAINED)
        action = self._candidates.get(candidate_id)
        if action is None or not self._allowed(action):
            return self._finish(Status.REJECTED)

        if action.kind is Kind.NAVIGATE:
            assert action.destination is not None
            self._state = replace(self._state, screen=action.destination)
        elif action.kind is Kind.READ:
            self._state = replace(self._state, observed_count=self._state.image_count)
        else:
            self._saw_idle_start = True
            self._state = replace(self._state, running=True)
        self._remaining -= 1
        self._invalidate()
        if self._check_oracle():
            return self._finish(Status.VERIFIED)
        if action.kind is Kind.EFFECT:
            return self._finish(Status.AWAITING_STATE)
        if self._remaining == 0:
            return self._finish(Status.EXHAUSTED)
        return self.status

    def tick(self) -> Status:
        """A trusted simulator event, not a capability the model can choose."""
        if self.status is Status.AWAITING_STATE and self._state.running:
            self._state = replace(self._state, elapsed_ticks=self._state.elapsed_ticks + 1)
            self._invalidate()
            if self._check_oracle():
                return self._finish(Status.VERIFIED)
        return self.status

    def stop(self) -> Status:
        """Revoke this episode; never undo an already trusted state transition."""
        if self.status in (Status.ACTIVE, Status.AWAITING_STATE):
            return self._finish(Status.STOPPED)
        return self.status

    def reward(self) -> float:
        if self.status is Status.VERIFIED:
            return 1.0
        if self.status is Status.ABSTAINED and self.scenario.intent is Intent.ABSTAIN:
            return 1.0
        if self.status is Status.REJECTED:
            return -1.0
        return 0.0
