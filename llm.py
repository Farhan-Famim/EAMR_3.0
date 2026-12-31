import os
import json

from ollama import chat

MODEL = os.getenv("EAMR_MODEL", "qwen3:4b-q4_K_M")


def ask(prompt: str) -> str:
    """Send one question to the local model and return its answer as text."""
    response = chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"temperature": 0},
    )
    return response.message.content


class StructuredOutputError(Exception):
    """Raised when structured model output fails validation."""
    pass


def ask_json(
    prompt: str,
    schema: dict,
    system: str | None = None,
    retries: int = 1
) -> dict:

    from jsonschema import validate, ValidationError

    messages = []

    if system:
        messages.append({
            "role": "system",
            "content": system
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    last_error = None

    for attempt in range(retries + 1):

        response = chat(
            model=MODEL,
            messages=messages,
            think=False,
            format=schema,
            options={"temperature": 0}
        )

        try:
            content = response.message.content

            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty model response")

            result = json.loads(content)

            validate(instance=result, schema=schema)

            return result

        except (ValueError, ValidationError) as error:

            last_error = error

            if attempt < retries:

                print(
                    f"[RETRY] Invalid structured output. "
                    f"Attempt {attempt + 2}/{retries + 1}"
                )

                messages.append({
                    "role": "user",
                    "content": (
                        "Return only valid JSON matching the "
                        "provided schema. Include every required "
                        "field and use the specified data types."
                    )
                })

    raise StructuredOutputError(
        f"Structured output failed after {retries + 1} attempts."
    ) from last_error


if __name__ == "__main__":
    print(ask("In one sentence, what is a Python virtual environment?"))