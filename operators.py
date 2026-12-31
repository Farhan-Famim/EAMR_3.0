from memory import Memory
from store import MemoryStore
from dependencies import propagate_retraction

def supersede(store: MemoryStore, old: Memory, new: Memory) -> None:
    """The world changed: close the old fact's valid interval, add the new one."""
    if new.valid_from < old.valid_from:
        raise ValueError("A superseding memory cannot start before the old one")
    old.valid_until = new.valid_from
    store.add(new)


def refine(store: MemoryStore, old: Memory, new: Memory) -> None:
    """Keep the old default untouched and add a conditional exception."""
    if not old.conditions.items() < new.conditions.items():
        raise ValueError(
            "An exception must be narrower than the old rule "
            "(it needs strictly more conditions)"
        )
    store.add(new)


def split(
    store: MemoryStore, old: Memory, new: Memory, old_scope: str | None = None
) -> None:
    """Both facts are true, but about different things (projects, people, ...)."""
    if old_scope is not None:
        old.scope = old_scope
    if old.scope == new.scope:
        raise ValueError("SPLIT needs the two memories to end up in different scopes")
    store.add(new)


def retract(store: MemoryStore, target: Memory):
    """The old statement was never true: flag it so it never counts again,
    then update the memories that were derived from it."""
    target.retracted = True
    return propagate_retraction(store, target)

def defer(store: MemoryStore, new: Memory) -> None:
    """A temporary state: keep it only for this session, not long-term."""
    store.working.append(new)

def promote(
    store: MemoryStore,
    rule: Memory,
    t: int,
    k: int = 4
) -> Memory | None:
    """Promote an eligible conditional rule to a new default."""

    # Verify that the exception exists and is eligible
    if store.memories.get(rule.id) is not rule:
        return None

    if not store.promotion_ready(rule, t, k):
        return None

    key = (rule.subject, rule.predicate, rule.scope)

    # Find the current default within the same scope
    defaults = [
        m for m in store.memories.values()
        if (m.subject, m.predicate, m.scope) == key
        and m.is_default()
        and m.is_valid_at(t)
    ]

    # Avoid ambiguous or unsupported promotion
    if len(defaults) != 1 or defaults[0].flagged:
        return None

    old = defaults[0]
    events = store.history[key]

    # Prevent promotion using outdated interaction history
    if events[0][0] < old.valid_from:
        return None

    # Protect rules with an existing expiry time
    if old.valid_until is not None or rule.valid_until is not None:
        return None

    new_id = f"promotion:{rule.id}:{t}"

    if new_id in store.memories:
        raise ValueError("Duplicate promotion ID")

    matches = sum(
        rule.conditions.items() <= ctx.items()
        for _, ctx in events
    )

    # Create a new unconditional memory
    new_default = Memory(
        id=new_id,
        subject=rule.subject,
        predicate=rule.predicate,
        value=rule.value,
        claim=(
            f"{rule.subject} {rule.predicate} "
            f"defaults to {rule.value}."
        ),
        conditions={},
        scope=rule.scope,
        valid_from=t,
        recorded_at=t,
        parents=[rule.id],
        evidence=[
            *rule.evidence,
            f"Promoted {rule.id} over {old.id} at {t} "
            f"({matches}/{len(events)} matches)"
        ]
    )

    # Close the previous default and insert the new one
    supersede(store, old, new_default)

    # Preserve the original exception as history
    rule.valid_until = t

    # Start a fresh interaction window
    store.history.pop(key)

    return new_default

if __name__ == "__main__":
    # SUPERSEDE: "We moved VisionX to JAX."
    store = MemoryStore()
    pytorch = Memory(
        id="m1", subject="VisionX", predicate="framework", value="PyTorch",
        claim="VisionX uses PyTorch.", valid_from=1, recorded_at=1,
    )
    jax = Memory(
        id="m2", subject="VisionX", predicate="framework", value="JAX",
        claim="We moved VisionX to JAX.", valid_from=6, recorded_at=6,
    )
    store.add(pytorch)
    supersede(store, pytorch, jax)
    print("SUPERSEDE")
    print("PyTorch valid at t=3:", pytorch.is_valid_at(3))
    print("PyTorch valid at t=7:", pytorch.is_valid_at(7))
    print("JAX valid at t=7:", jax.is_valid_at(7))

    # REFINE: Kubernetes default + Docker exception
    store = MemoryStore()
    k8s = Memory(
        id="m1", subject="user", predicate="deploys_on", value="Kubernetes",
        claim="We deploy everything on Kubernetes.", valid_from=1, recorded_at=1,
    )
    docker = Memory(
        id="m2", subject="user", predicate="deploys_on", value="Docker",
        claim="For this quick experiment, just use Docker.",
        conditions={"task_type": "experiment"}, valid_from=5, recorded_at=5,
    )
    store.add(k8s)
    refine(store, k8s, docker)
    print("REFINE")
    print("Kubernetes valid_until:", k8s.valid_until)
    print("Docker conditions:", docker.conditions)
    print("Memories in store:", len(store.memories))