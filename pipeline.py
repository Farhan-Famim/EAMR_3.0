import os
from readside import shortlist

import re
from judge import find_extra_condition
from dataclasses import dataclass

from memory import Memory
from store import MemoryStore
from operators import supersede, refine, split, retract, defer
from judge import different_entity, is_exception, is_retraction, is_transient
from extract import extract_claim
from llm import StructuredOutputError

def norm(text: str) -> str:
    return text.strip().lower().replace("_", " ")


@dataclass
class Decision:
    op: str                      # add, supersede, refine, split, retract, defer or noop
    target: str | None = None    # id of the existing memory it revises
    old_scope: str | None = None  # for split: scope to give the existing memory
    new_scope: str | None = None  # for split: scope to give the new memory
    new_conditions: dict | None = None  # for supersede: conditions to give the new memory

def claim_to_memory(claim: dict, id: str, t: int, text: str) -> Memory:
    """Turn an extracted claim into a Memory that starts at time t."""
    return Memory(
        id=id,
        subject=claim["subject"],
        predicate=claim["predicate"],
        value=claim["value"],
        claim=text,
        conditions={
            norm(k).replace(" ", "_"): norm(v) for k, v in claim["conditions"].items()
        },
        scope=claim["scope"],
        valid_from=t,
        recorded_at=t,
        evidence=[f"Session {t}: {text}"],
    )


def known_claims(store: MemoryStore, t: int) -> list[dict]:
    """Existing memories, in the form the extraction prompt expects."""
    return [
        {
            "subject": m.subject, "predicate": m.predicate, "value": m.value,
            "conditions": m.conditions, "scope": m.scope,
        }
        for m in store.memories.values()
        if m.is_valid_at(t)
    ]

def retrieve_claim_hints(
    store: MemoryStore,
    text: str,
    t: int
) -> list[dict]:
    """Retrieve relevant naming hints for claim extraction."""

    limit = int(os.getenv("EAMR_WRITE_TOP_K", "5"))

    # Original full-context behaviour
    if limit <= 0:
        return known_claims(store, t)

    groups = {}

    for m in store.memories.values():

        if not m.is_valid_at(t):
            continue

        key = (
            m.subject,
            m.predicate,
            m.scope
        )

        groups.setdefault(key, []).append(m)

    if len(groups) <= limit:
        return known_claims(store, t)

    selected = shortlist(
        store,
        groups,
        text,
        t,
        limit=limit
    )

    hints = []

    for key in selected:

        for m in groups[key]:

            hints.append({
                "subject": m.subject,
                "predicate": m.predicate,
                "value": m.value,
                "conditions": dict(m.conditions),
                "scope": m.scope
            })

    return hints


def pick_retraction_target(
    candidates: list[Memory],
    new: Memory,
    text: str
) -> Memory | None:

    new_value = norm(new.value)

    if not new_value:
        return None

    # Primary check: exact value consistency
    matching = [
        m for m in candidates
        if norm(m.value) == new_value
    ]

    if matching:
        return max(matching, key=lambda m: m.recorded_at)

    # Fallback: explicit correction with an absence value
    absence_values = {"none", "no", "false", "null"}

    correction_pattern = (
        r"\b(?:ignore that|disregard that|scratch that|"
        r"correction|i was mistaken|i was wrong|"
        r"i misread|i confused|never actually)\b"
    )

    if (
        new_value in absence_values
        and len(candidates) == 1
        and candidates[0].conditions == new.conditions
        and re.search(correction_pattern, text, re.IGNORECASE)
    ):
        return candidates[0]

    return None


def decide(store: MemoryStore, new: Memory, text: str) -> Decision:
    """Choose the operator for a new memory, following the paper's write path."""
    t = new.valid_from
    candidates = [
        m for m in store.memories.values()
        if norm(m.subject) == norm(new.subject)
        and norm(m.predicate) == norm(new.predicate)
        and m.is_valid_at(t)
    ]
    if not candidates:
        return Decision("add")

    # 1. Scope check (code)
    same_scope = [m for m in candidates if norm(m.scope) == norm(new.scope)]
    if not same_scope:
        return Decision("split", candidates[0].id)
    latest = max(same_scope, key=lambda m: m.recorded_at)

    # 2. Retraction check (model). This runs before the transient check on purpose:
    #    a correction ("ignore that, I never ...") must not be mistaken for a
    #    passing remark.
    retraction_result = is_retraction(latest.claim, text)

    print(
        f"    [RETRACTION CHECK] judge={retraction_result} | "
        f"old={latest.value} | new={new.value}"
    )

    if retraction_result:
        target = pick_retraction_target(same_scope, new, text)

        if target is not None:
            return Decision("retract", target.id)

        print("    [RETRACTION CHECK] No consistent target found.")

    # 3. Transient check (model)
    if is_transient(text):
        return Decision("defer")

    # Check for missing nested conditions
    if new.conditions:

        identical = [
            m for m in same_scope
            if m.conditions == new.conditions
            and norm(m.value) != norm(new.value)
        ]

        if identical:

            previous = max(
                identical,
                key=lambda m: m.recorded_at
            )

            extra = find_extra_condition(
                previous.claim,
                text,
                new.conditions
            )

            if extra:
                new.conditions.update(extra)

                print(
                    f"    [CONDITION RECOVERY] Added: {extra}"
                )

    # 4. Condition check: a narrower condition than an existing rule?
    narrower = [m for m in same_scope if m.conditions.items() < new.conditions.items()]
    if narrower:
        best = max(narrower, key=lambda m: len(m.conditions))
        if is_exception(best.claim, text):  # model: only in that situation?
            return Decision("refine", best.id)
        # a general change with a reason attached ("... because ..."): replace it
        return Decision("supersede", best.id, new_conditions=dict(best.conditions))

    # 5. Fallback: replace the rule with the same conditions, unless the two
    #    statements turn out to be about different things
    same_conditions = [m for m in same_scope if m.conditions == new.conditions]
    if same_conditions:
        target = max(same_conditions, key=lambda m: m.recorded_at)
        if norm(target.value) == norm(new.value):
            return Decision("noop", target.id)
        labels = different_entity(target.claim, text)  # model
        if labels:
            old_label, new_label = labels
            return Decision(
                "split", target.id,
                old_scope=f"entity:{old_label}", new_scope=f"entity:{new_label}",
            )
        return Decision("supersede", target.id)
    return Decision("add")


def apply_decision(store: MemoryStore, decision: Decision, new: Memory) -> None:
    """Carry out a decision using the deterministic operators."""
    target = store.get(decision.target) if decision.target else None
    if decision.op == "add":
        store.add(new)
    elif decision.op == "supersede":
        if decision.new_conditions is not None:
            new.conditions = dict(decision.new_conditions)
        supersede(store, target, new)
    elif decision.op == "refine":
        refine(store, target, new)
    elif decision.op == "split":
        if decision.new_scope:
            new.scope = decision.new_scope
        split(store, target, new, old_scope=decision.old_scope)
    elif decision.op == "retract":
        retract(store, target)
    elif decision.op == "defer":
        defer(store, new)
    # "noop": nothing to change

def write_observation(
    store: MemoryStore,
    text: str,
    t: int,
    mem_id: str,
    *,
    derived: bool = False,
    retry: bool = False
) -> Decision:
    """Process an observation with reversible safe fallback."""

    previous = store.pending.get(mem_id)

    if retry:
        if not previous or (text, derived) != (
            previous["text"], previous["derived"]
        ):
            raise ValueError("Retry must match the pending observation")

        if t < previous["t"] or any(
            m.recorded_at > t for m in store.memories.values()
        ):
            raise ValueError("Retry at the current session time")

    if mem_id in store.memories or (previous and not retry):
        raise ValueError(f"Duplicate observation ID: {mem_id}")

    stage = "derive" if derived else "extract"
    new = None

    try:

        if derived:
            from consolidate import derive_memory

            new = derive_memory(store, text, t, mem_id)
            decision = Decision("derive")

        else:
            hints = retrieve_claim_hints(store, text, t)
            claim = extract_claim(text, hints)

            new = claim_to_memory(
                claim, mem_id, t, text
            )

            stage = "decide"

            decision = decide(store, new, text)

    except StructuredOutputError as error:

        store.pending[mem_id] = {
            "text": text,
            "t": previous["t"] if previous else t,
            "derived": derived,
            "stage": stage,
            "candidate": new,
            "error": str(error)
        }

        return Decision("pending")

    # All required model calls succeeded
    if previous:
        new.evidence.append(
            f"Original observation at session {previous['t']}: {text}"
        )

    if derived:
        store.add(new)

    else:
        # V3.1: Evidence-preserving consolidation
        if decision.op in {"noop", "add", "refine"}:

            from consolidate import merge_duplicate

            existing = merge_duplicate(store, new)

            if existing is not None:

                print(
                    f"    [CONSOLIDATION] {new.id} "
                    f"merged into {existing.id}"
                )

                decision = Decision("noop", existing.id)

        apply_decision(store, decision, new)

    store.pending.pop(mem_id, None)

    return decision


def retry_pending(
    store: MemoryStore,
    mem_id: str,
    t: int
) -> Decision:
    """Reprocess a previously unresolved observation."""

    if mem_id not in store.pending:
        raise ValueError(f"No pending observation: {mem_id}")

    item = store.pending[mem_id]

    return write_observation(
        store=store,
        text=item["text"],
        t=t,
        mem_id=mem_id,
        derived=item["derived"],
        retry=True
    )