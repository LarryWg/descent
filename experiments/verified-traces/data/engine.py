"""Deterministic, bounded synthetic UI. No device, tools, processes, or I/O."""
from dataclasses import dataclass, replace

MAX_DECISIONS = 5


@dataclass(frozen=True)
class State:
    view: str = "home"
    item: int | None = None
    selected: int | None = None
    read_receipt: tuple[int, str] | None = None
    selection_receipt: int | None = None


@dataclass(frozen=True)
class Move:
    key: str
    effect: str
    label: tuple[str, str]
    destination: str = ""
    target: int | None = None


@dataclass(frozen=True)
class Goal:
    effect: str
    target: int


class Episode:
    def __init__(self, domain, goal, initial):
        self.domain, self.goal, self.initial = domain, goal, initial
        self.state = initial
        self.revision = 0
        self.decisions = 0
        self.pending = None
        self.result = "active"

    def moves(self):
        if self.result != "active" or self.pending is not None:
            return []
        home = Move("home", "NAVIGATE", ("Return to exhibit home", "返回展览首页"), "home")
        catalog = Move("catalog", "NAVIGATE", ("Open exhibit catalog", "打开展览目录"), "catalog")
        index = Move("index", "NAVIGATE", ("Browse specimen index", "浏览样本索引"), "index")
        info = Move("info", "READ", ("Read view title", "读取页面标题"))
        err = Move("check", "READ", ("Read display ID", "读取展柜编号"))
        archive = Move("archive", "NAVIGATE", ("Open sample archive", "打开样本存档"), "archive")
        view = self.state.view
        if view == "home":
            return [catalog, archive, info, home, err]
        if view in ("catalog", "archive"):
            return [index, home, archive, info, err]
        if view == "index":
            return [
                Move(f"detail-{i}", "NAVIGATE", (f"Open {en} detail", f"打开{zh}详情"), "detail", i)
                for i, (en, zh, _) in enumerate(self.domain[2])
            ] + [catalog, home]
        assert view == "detail" and self.state.item is not None
        number = self.state.item
        name = self.domain[2][number]
        return [
            Move("read", "READ", (f"Read metadata for {name[0]}", f"读取{name[1]}的资料"), target=number),
            Move("select", "MUTATE", (f"Select {name[0]} as the local sample", f"在本地选中{name[1]}"), target=number),
            index, catalog, home,
        ]

    def stop(self):
        self.pending = None
        self.result = "stopped"
        self.revision += 1

    def step(self, revision, key):
        if self.result != "active" or self.pending is not None:
            return
        if revision != self.revision or self.decisions >= MAX_DECISIONS:
            self.result = "rejected"
            return
        self.revision += 1
        self.decisions += 1
        if key == "abstain":
            self.result = "abstained"
            return
        move = next((m for m in self.moves() if m.key == key), None)
        if move is None or self.goal is None:
            self.result = "rejected"
            return
        if move.effect == "NAVIGATE":
            if (move.destination == "detail" and move.target != self.goal.target):
                self.result = "rejected"
                return
            self.state = replace(self.state, view=move.destination, item=move.target)
        elif (
            move.effect == self.goal.effect and move.target == self.goal.target
            and self.state.item == self.goal.target
        ):
            self.pending = move
        else:
            self.result = "rejected"
            return
        if self.pending is None and self.decisions >= MAX_DECISIONS and not self.verified():
            self.result = "exhausted"

    def acknowledge(self):
        """Independent simulator event. Cannot be supplied by a model action."""
        move = self.pending
        if self.result != "active" or move is None:
            return
        self.pending = None
        self.revision += 1
        if move.effect == "READ":
            self.state = replace(self.state, read_receipt=(move.target, self.domain[2][move.target][2]))
        else:
            self.state = replace(self.state, selected=move.target, selection_receipt=move.target)

    def witness(self):
        """Check the native-like end state, not the decision text or click return."""
        if self.goal is None:
            return ("unchanged", self.state == self.initial) if self.result == "abstained" else None
        if self.result != "active" or self.pending is not None:
            return None
        goal, state = self.goal, self.state
        if state.view != "detail" or state.item != goal.target:
            return None
        if goal.effect == "NAVIGATE" and (self.initial.view, self.initial.item) != (state.view, state.item):
            return ("visible_detail", state.item)
        if goal.effect == "READ" and state.read_receipt == (goal.target, self.domain[2][goal.target][2]) and state.selected == self.initial.selected:
            return ("read_receipt", state.read_receipt)
        if goal.effect == "MUTATE" and self.initial.selected != goal.target == state.selected == state.selection_receipt:
            return ("selection_receipt", state.selection_receipt)
        return None

    def verified(self):
        w = self.witness()
        return w is not None and w != ("unchanged", False)
