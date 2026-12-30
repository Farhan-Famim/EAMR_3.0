# Ignore: (Update check on git and kaggle)
import re
from llm import ask_json

CLAIM_SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "predicate": {"type": "string"},
        "value": {"type": "string"},
        "conditions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["key", "value"],
            },
        },
        "scope": {"type": "string"},
    },
    "required": ["subject", "predicate", "value", "conditions", "scope"],
}

SYSTEM_PROMPT = """You turn ONE sentence from a user into a structured memory.

Return JSON with these fields:
- subject: who or what the fact is about. Use "user" when the speaker talks about themselves or their own habits. If the sentence is about a named person other than the speaker (for example Maya), or about a named product, tool, team, service, project, client or region (for example "the billing app" or "the Europe region"), use that name as the subject.
- predicate: a short snake_case name for the property being stated (for example "commute_mode").
- value: the actual answer to the property being stated, in short plain words. Preserve the intended meaning, including negation.
  - For a choice or preference, extract the chosen item or action.
  - For complete avoidance or absence of consumption, use "none".
  - For rules about whether something is permitted or used, use "allow" or "avoid" when appropriate.
  - Never extract an adverb, reason, quantity, time or condition as the value unless the property itself asks for it.
  - Keep qualifiers in conditions when they describe when the rule applies.
  - Preserve specific names, technical terms and multi-word values.
  - Preserve explicitly stated numerical quantities, including zero, even when they indicate absence.
  - If the property represents a count, amount, limit or measurement, retain the stated quantity and its relevant unit.
  - Use "none" for absence only when no explicit numerical quantity is given.
- conditions: situations in which the fact applies, as a list of key/value pairs. Use them for a kind of task, an occasion, a day, an audience or a period, as in "for this one-off report", "on weekends" or "when writing to my boss". The key is a short snake_case name for the kind of situation; the value is the specific situation. A reason given with "because" is not a condition. Use an empty list if the fact applies in general.
- scope: almost always "global". Use "doc:<kind>" or "context:<name>" ONLY when the sentence says the fact holds for one kind of document or one particular setting (for example "doc:contract" or "context:work"). Never use scope for a person, project or service (those are subjects), and never for a kind of task, an occasion, a day or a situation: those are conditions.

Rules:
- IMPORTANT: When the speaker corrects or retracts an earlier statement, extract the ORIGINAL fact being withdrawn.
- For corrections, reuse the original subject, predicate, value, conditions and scope from the matching stored memory.
- Never replace the withdrawn value with "none", "avoid", "false" or "no".
- Correction rules take priority over all other value extraction rules.
- A genuine change from one value to another is not a correction. Extract the new value normally.
- If the sentence states a general rule AND an exception to it, extract the exception: the value that applies in the special situation, with that situation as the condition. Do not extract the general rule.
- If known memories are listed and the sentence is about the same property, reuse the same subject and predicate exactly. Reuse their condition keys too.
- Extract ALL independent conditions that restrict when a rule applies.
- When a new rule is a narrower version of an existing conditional rule, preserve the existing applicable condition keys and values and add the additional restriction as a separate condition.
- Do not combine independent restrictions into a single condition value.
- Do not inherit conditions that are unrelated to the new statement.

Examples:

Sentence: I take the 8:15 train to campus.
JSON: {"subject": "user", "predicate": "commute_mode", "value": "8:15 train", "conditions": [], "scope": "global"}

Sentence: During exams I study at the library.
JSON: {"subject": "user", "predicate": "study_place", "value": "library", "conditions": [{"key": "period", "value": "exams"}], "scope": "global"}

Sentence: For this one-off report, skip the cover page.
JSON: {"subject": "user", "predicate": "cover_page", "value": "skip", "conditions": [{"key": "document_kind", "value": "one-off report"}], "scope": "global"}

Sentence: Project Atlas is licensed under MIT.
JSON: {"subject": "Project Atlas", "predicate": "license", "value": "MIT", "conditions": [], "scope": "global"}

Sentence: Dana prefers phone calls.
JSON: {"subject": "Dana", "predicate": "contact_preference", "value": "phone calls", "conditions": [], "scope": "global"}

Sentence: Priya takes her tea black because she dislikes milk.
JSON: {"subject": "Priya", "predicate": "tea_preference", "value": "black", "conditions": [], "scope": "global"}

Sentence: I send contracts as PDF files.
JSON: {"subject": "user", "predicate": "send_format", "value": "PDF files", "conditions": [], "scope": "doc:contract"}

Sentence: Invoices get filed monthly, except urgent ones: file those immediately.
JSON: {"subject": "user", "predicate": "invoice_filing", "value": "immediately", "conditions": [{"key": "urgency", "value": "urgent invoices"}], "scope": "global"}

Sentence: Forget it, I never owned a bike.
JSON: {"subject": "user", "predicate": "owns", "value": "bike", "conditions": [], "scope": "global"}

Sentence: I completely avoid sugary drinks.
JSON: {"subject": "user", "predicate": "sugary_drink_consumption", "value": "none", "conditions": [], "scope": "global"}

Sentence: Never use abbreviations in formal letters.
JSON: {"subject": "user", "predicate": "abbreviation_usage", "value": "avoid", "conditions": [{"key": "document_kind", "value": "formal letters"}], "scope": "global"}

Sentence: For internal messages, abbreviations are acceptable.
JSON: {"subject": "user", "predicate": "abbreviation_usage", "value": "allow", "conditions": [{"key": "document_kind", "value": "internal messages"}], "scope": "global"}

Sentence: For international deliveries, use express shipping.
JSON: {"subject": "user", "predicate": "shipping_method", "value": "express shipping", "conditions": [{"key": "delivery_type", "value": "international"}], "scope": "global"}

Sentence: For fragile international deliveries, use insured shipping.
JSON: {"subject": "user", "predicate": "shipping_method", "value": "insured shipping", "conditions": [{"key": "delivery_type", "value": "international"}, {"key": "item_type", "value": "fragile"}], "scope": "global"}

Sentence: Actually, I was mistaken. I never owned a motorcycle.
JSON: {"subject": "user", "predicate": "owns", "value": "motorcycle", "conditions": [], "scope": "global"}

Sentence: Disregard my earlier statement. Our application never used MongoDB.
JSON: {"subject": "application", "predicate": "database", "value": "MongoDB", "conditions": [], "scope": "global"}

Sentence: We switched our application database from MongoDB to PostgreSQL.
JSON: {"subject": "application", "predicate": "database", "value": "PostgreSQL", "conditions": [], "scope": "global"}
"""

def build_prompt(text: str, known: list[dict]) -> str:
    lines = []
    if known:
        lines.append("Known memories:")
        for k in known:
            lines.append(
                f"- subject={k['subject']} predicate={k['predicate']} "
                f"value={k['value']} conditions={k['conditions']} scope={k['scope']}"
            )
    lines.append(f"Sentence: {text}")
    return "\n".join(lines)

PROPERTY_SYSTEM = """You decide whether a new sentence gives a value for a property that is already stored, or is about something new.

You are given numbered stored properties (who or what, which property, its scope, and the stored values) and one sentence.

Choose the number of a stored property if the sentence states, changes, restates, corrects or makes an exception to that SAME property of the SAME person, thing, place or kind of thing.
Choose "new" if the sentence is about a different property, or about a different person, place, service or kind of thing, even if it sounds similar.

Return JSON: {"choice": "<number or new>"}.

Examples:

Stored properties:
1) user | commute mode | scope global: 8:15 train
2) user | study place | scope global: library (if period = exams)
Sentence: I switched to cycling to campus.
JSON: {"choice": "1"}

Stored properties:
1) Dana | contact preference | scope global: phone calls
Sentence: Raj prefers email.
JSON: {"choice": "new"}

Stored properties:
1) user | report format | scope global: Word; PDF (if audience = clients)
Sentence: I keep my notes in a paper notebook.
JSON: {"choice": "new"}

Stored properties:
1) inventory API | rate limit | scope global: 100 per minute
Sentence: The orders API is limited to 50 per minute.
JSON: {"choice": "new"}

Stored properties:
1) inventory API | rate limit | scope global: 100 per minute
Sentence: The inventory API is now limited to 200 per minute.
JSON: {"choice": "1"}

Stored properties:
1) user | study place | scope global: library
Sentence: At exam time I study at the cafe instead.
JSON: {"choice": "1"}
"""


def describe_property(items: list[dict]) -> str:
    parts = []
    for k in items:
        if k["conditions"]:
            cond = ", ".join(f"{a} = {b}" for a, b in k["conditions"].items())
            parts.append(f"{k['value']} (if {cond})")
        else:
            parts.append(k["value"])
    return "; ".join(parts)


def choose_property(text: str, known: list[dict]):
    """Which stored (subject, predicate) does this sentence give a value for?
    None means the sentence is about something new."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for k in known:
        groups.setdefault((k["subject"], k["predicate"], k["scope"]), []).append(k)
    keys = list(groups)
    lines = [
        f"{i}) {subj} | {pred.replace('_', ' ')} | scope {scope}: "
        f"{describe_property(groups[(subj, pred, scope)])}"
        for i, (subj, pred, scope) in enumerate(keys, start=1)
    ]
    schema = {
        "type": "object",
        "properties": {
            "choice": {
                "type": "string",
                "enum": [str(i) for i in range(1, len(keys) + 1)] + ["new"],
            }
        },
        "required": ["choice"],
    }
    prompt = "Stored properties:\n" + "\n".join(lines) + f"\nSentence: {text}"
    choice = ask_json(prompt, schema, system=PROPERTY_SYSTEM)["choice"]
    if choice == "new":
        return None
    subj, pred, _scope = keys[int(choice) - 1]
    return subj, pred

USE_PROPERTY_CHOICE = False  # False: show the model all stored memories as naming hints

SCHEDULE_GUIDANCE = """
Additional rules for scheduled events:

- When a statement specifies WHEN an event occurs, preserve
  the complete schedule as the value, including the day,
  time and timezone when available.
- Use a schedule-related predicate for scheduled events.
- If both frequency and a specific day are given, preserve
  the specific day rather than only the frequency.
- A day that specifies when an event occurs belongs in
  the value, not in conditions.
- A day that changes an existing preference or behaviour
  remains a condition.
- Preserve the relevant person, organization, project or
  region associated with the event.
- Existing correction and retraction rules still apply.

Examples:

Sentence: Weekly planning meetings take place on Tuesdays.
JSON: {"subject": "user", "predicate": "planning_meeting_schedule", "value": "Tuesdays", "conditions": [], "scope": "global"}

Sentence: The finance server runs backups on Fridays at 9pm UTC.
JSON: {"subject": "finance server", "predicate": "backup_schedule", "value": "Fridays at 9pm UTC", "conditions": [], "scope": "global"}

Sentence: On Fridays, I work from home.
JSON: {"subject": "user", "predicate": "work_location", "value": "home", "conditions": [{"key": "day", "value": "fridays"}], "scope": "global"}
"""


def has_schedule_expression(text: str) -> bool:
    pattern = (
        r"\b(?:monday|tuesday|wednesday|thursday|friday|"
        r"saturday|sunday)s?\b"
    )
    return bool(re.search(pattern, text, re.IGNORECASE))

def extract_claim(text: str, known: list[dict] | None = None) -> dict:
    """Turn one sentence into a structured claim (a plain dict)."""
    known = known or []
    chosen = None
    hints = known
    if USE_PROPERTY_CHOICE and known:
        chosen = choose_property(text, known)
        hints = [k for k in known if chosen and (k["subject"], k["predicate"]) == chosen]
    system_prompt = SYSTEM_PROMPT

    if has_schedule_expression(text):
        system_prompt += "\n" + SCHEDULE_GUIDANCE

    raw = ask_json(
        build_prompt(text, hints),
        CLAIM_SCHEMA,
        system=system_prompt
    )
    claim = {
        "subject": raw["subject"].strip(),
        "predicate": raw["predicate"].strip(),
        "value": raw["value"].strip(),
        "conditions": {c["key"].strip(): c["value"].strip() for c in raw["conditions"]},
        "scope": raw["scope"].strip() or "global",
    }
    if chosen:
        claim["subject"], claim["predicate"] = chosen  # force the stored name
    return claim