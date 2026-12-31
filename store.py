from memory import Memory
from collections import deque

def conditions_compatible(a: dict[str, str], b: dict[str, str]) -> bool:
    """True if some situation could satisfy both sets of conditions."""
    for key in a.keys() & b.keys():
        if a[key] != b[key]:
            return False
    return True


def scopes_overlap(a: str, b: str) -> bool:
    return a == b or a == "global" or b == "global"


def intervals_overlap(a: Memory, b: Memory) -> bool:
    """True if the two valid-time intervals share any moment."""
    a_end = float("inf") if a.valid_until is None else a.valid_until
    b_end = float("inf") if b.valid_until is None else b.valid_until
    return a.valid_from < b_end and b.valid_from < a_end


class MemoryStore:
    def __init__(self, window=5):

        if window < 1:
            raise ValueError("Window must be positive")

        self.memories: dict[str, Memory] = {}
        self.working: list[Memory] = []

        # Exception promotion tracking
        self.window = window
        self.history = {}
        # Unresolved observations awaiting safe reprocessing
        self.pending: dict[str, dict] = {}

    def record_interaction(
        self,
        rule: Memory,
        context: dict[str, str],
        t: int
    ) -> None:
        """Record a relevant interaction for a property and scope."""

        key = (rule.subject, rule.predicate, rule.scope)

        events = self.history.setdefault(
            key, deque(maxlen=self.window)
        )

        events.append((t, dict(context)))


    def promotion_ready(
        self,
        rule: Memory,
        t: int,
        k: int = 4
    ) -> bool:
        """Check whether an exception qualifies for promotion."""

        if not 1 <= k <= self.window:
            raise ValueError("k must be between 1 and window")

        if rule.is_default() or rule.flagged or not rule.is_valid_at(t):
            return False

        key = (rule.subject, rule.predicate, rule.scope)

        recent = [
            ctx for when, ctx in self.history.get(key, ())
            if rule.valid_from <= when <= t
        ]

        # Require a complete interaction window
        if len(recent) < self.window:
            return False

        matches = sum(
            rule.conditions.items() <= ctx.items()
            for ctx in recent
        )

        return matches >= k

    def add(self, memory: Memory) -> None:
        if memory.id in self.memories:
            raise ValueError(f"Memory id {memory.id} already exists")
        self.memories[memory.id] = memory

    def get(self, memory_id: str) -> Memory:
        return self.memories[memory_id]

    def end_session(self) -> None:
        """Forget all session-only (working) memories."""
        self.working.clear()

    def find_conflicts(self, new: Memory) -> list[Memory]:
        """Existing memories that might conflict with `new`."""
        return [
            m
            for m in self.memories.values()
            if m.id != new.id and not m.retracted
            and m.subject == new.subject
            and m.predicate == new.predicate
            and m.value != new.value
            and scopes_overlap(m.scope, new.scope)
            and intervals_overlap(m, new)
            and conditions_compatible(m.conditions, new.conditions)
        ]


if __name__ == "__main__":
    store = MemoryStore()

    k8s = Memory(
        id="m1", subject="user", predicate="deploys_on", value="Kubernetes",
        claim="We deploy everything on Kubernetes.",
        valid_from=1, recorded_at=1,
    )
    docker = Memory(
        id="m2", subject="user", predicate="deploys_on", value="Docker",
        claim="For this quick experiment, just use Docker.",
        conditions={"task_type": "experiment"},
        valid_from=5, recorded_at=5,
    )
    store.add(k8s)
    print("Docker conflicts with:", [m.id for m in store.find_conflicts(docker)])

    # Two memories whose conditions can never both be true: no conflict
    weekend = Memory(
        id="m3", subject="user", predicate="drives", value="SUV",
        claim="On weekends I take my wife's SUV.",
        conditions={"day": "weekend"}, valid_from=3, recorded_at=3,
    )
    weekday = Memory(
        id="m4", subject="user", predicate="drives", value="hatchback",
        claim="On weekdays I drive my hatchback.",
        conditions={"day": "weekday"}, valid_from=4, recorded_at=4,
    )
    store.add(weekend)
    print("Weekday conflicts with:", [m.id for m in store.find_conflicts(weekday)])