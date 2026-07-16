import json
import math
from typing import Any


STATE_START = "START"
STATE_MINUS = "MINUS"
STATE_INTEGER = "INTEGER"
STATE_DECIMAL_POINT = "DECIMAL_POINT"
STATE_DECIMAL = "DECIMAL"
STATE_DONE = "DONE"
STATE_STRING_START = "STRING_START"
STATE_STRING = "STRING"


def load_function_names(path:
                        str = "data/input/functions_definition.json"
                        ) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        functions = json.load(f)
    return [func["name"] for func in functions]


FUNCTION_NAMES = load_function_names()


def is_valid_number_token(state: str, token_str: str) -> bool:
    """Return whether a token string is valid for the current number state."""
    if state == STATE_START:
        if token_str.isdigit():
            return True
        if token_str == "-":
            return True
        if token_str.startswith("-") and token_str[1:].isdigit():
            return True
        return False

    if state == STATE_MINUS:
        return token_str.isdigit()

    if state == STATE_INTEGER:
        return token_str.isdigit() or token_str in {".", ",", "}"}

    if state == STATE_DECIMAL_POINT:
        return token_str.isdigit()

    if state == STATE_DECIMAL:
        return token_str.isdigit() or token_str in {",", "}"}

    return False


def choose_next_number_token(
    state: str, id_to_token: dict[int, str], logits: list[float]
) -> tuple[int, str]:
    """Choose the highest-scoring valid next token for number decoding."""
    valid_token_ids = []
    for token_id, token_str in id_to_token.items():
        if is_valid_number_token(state, token_str):
            valid_token_ids.append(token_id)

    if not valid_token_ids:
        raise ValueError(f"No valid number tokens for state {state}")

    best_token_id = max(valid_token_ids, key=lambda token_id: logits[token_id])
    return best_token_id, id_to_token[best_token_id]


def is_valid_string_token(state: str, token_str: str,
                          current: str = "") -> bool:
    """Return whether a token string is valid for the current string state."""

    if state == STATE_STRING_START:
        return token_str.startswith('"')

    if state == STATE_STRING:
        if '"' not in token_str:
            return True

        if token_str == '"':
            return True

        if token_str.endswith('"') and token_str.count('"') == 1:
            return True
        return False
    return False


def choose_next_string_token(
    state: str,
    id_to_token: dict[int, str],
    logits: list[float],
    current: str = "",
) -> tuple[int, str]:
    """Choose the highest-scoring valid next token for string decoding."""
    valid_token_ids = []
    for token_id, token_str in id_to_token.items():
        if is_valid_string_token(state, token_str, current):
            valid_token_ids.append(token_id)

    if not valid_token_ids:
        raise ValueError(f"No valid string tokens for state {state}")

    best_token_id = max(valid_token_ids, key=lambda token_id: logits[token_id])
    return best_token_id, id_to_token[best_token_id]


def update_number_state(state: str, token_str: str) -> str:
    """Advance the number parser state after consuming a token."""
    if state == STATE_START:
        if token_str == "-":
            return STATE_MINUS
        if token_str.isdigit() or (
            token_str.startswith("-") and token_str[1:].isdigit()
        ):
            return STATE_INTEGER
        return state

    if state == STATE_MINUS:
        return STATE_INTEGER if token_str.isdigit() else state

    if state == STATE_INTEGER:
        if token_str == ".":
            return STATE_DECIMAL_POINT
        if token_str.isdigit():
            return STATE_INTEGER
        if token_str in {",", "}"}:
            return STATE_DONE
        return state

    if state == STATE_DECIMAL_POINT:
        return STATE_DECIMAL if token_str.isdigit() else state

    if state == STATE_DECIMAL:
        if token_str.isdigit():
            return STATE_DECIMAL
        if token_str in {",", "}"}:
            return STATE_DONE
        return state

    return state


def generate_number(
    context: str, id_to_token: dict[int, str], model: Any
) -> tuple[str, str]:
    """Generate a complete number value using constrained decoding."""
    state = STATE_START
    current = ""
    stopping_token = ""

    while state != STATE_DONE:
        full_text = context + current
        input_ids = model.encode(full_text)[0].tolist()
        logits = list(model.get_logits_from_input_ids(input_ids))

        _, token_str = choose_next_number_token(state, id_to_token, logits)

        if token_str in {",", "}"}:
            stopping_token = token_str
        else:
            current += token_str

        state = update_number_state(state, token_str)

    return current, stopping_token


def update_string_state(state: str, token_str: str) -> str:
    """Advance the string parser state after consuming a token."""

    if state == STATE_STRING_START:
        if token_str.endswith('"') and token_str != '"':
            return STATE_DONE
        return STATE_STRING

    if state == STATE_STRING:
        if token_str.endswith('"'):
            return STATE_DONE
        return STATE_STRING

    return state


def generate_string(
    context: str, id_to_token: dict[int, str], model: Any
) -> tuple[str, str]:
    """Generate string content — context
    should already end with opening quote."""
    current = ""
    max_tokens = 100

    for _ in range(max_tokens):
        full_text = context + current
        input_ids = model.encode(full_text)[0].tolist()
        logits = list(model.get_logits_from_input_ids(input_ids))

        valid_ids = [
            tid for tid, tstr in id_to_token.items()
            if '"' not in tstr
        ]
        closing_ids = [
            tid for tid, tstr in id_to_token.items()
            if tstr == '"'
        ]

        masked = list(logits)
        allowed = set(valid_ids + closing_ids)
        for i in range(len(masked)):
            if i not in allowed:
                masked[i] = -math.inf

        best_id = max(range(len(masked)), key=lambda i: masked[i])
        token_str = id_to_token[best_id]

        if token_str == '"':
            break
        current += token_str

    return current, ""


def valid_function_name_tokens(current: str,
                               id_to_token: dict[int, str]) -> set[int]:
    """
    Return the token IDs that can legally follow the current partial
    function name.
    """
    valid = set()

    for token_id, token_str in id_to_token.items():
        candidate = current + token_str

        if any(name.startswith(candidate) for name in FUNCTION_NAMES):
            valid.add(token_id)

    return valid


def build_function_context(
    prompt: str, functions: list[dict[str, Any]]
) -> str:
    """
    Build the static prompt that describes the available functions.
    This only needs to be called once before decoding begins.
    """
    context = "Available functions:\n"

    for fn in functions:
        context += f"- {fn['name']}: {fn['description']}\n"

    context += (f'"\nUser request: {prompt}\nWhich'
                f'function should be called? {{"name": "')

    return context


def choose_next_function_token(
    context: str,
    current: str,
    candidates: list[str],
    id_to_token: dict[int, str],
    model: Any,
) -> tuple[int, str]:
    """
    Choose the next token of the function name using constrained decoding.
    """
    full_text = context + current

    input_ids = model.encode(full_text)[0].tolist()
    logits = list(model.get_logits_from_input_ids(input_ids))
    for token_id, token_str in id_to_token.items():
        candidate = current + token_str

        if not any(name.startswith(candidate) for name in candidates):
            logits[token_id] = -math.inf
    for token_id in range(len(logits)):
        if token_id not in id_to_token:
            logits[token_id] = -math.inf
    best_token_id = max(range(len(logits)), key=lambda i: logits[i])

    return best_token_id, id_to_token[best_token_id]


def choose_next_parameter_token(
    context: str,
    current: str,
    candidates: list[str],
    id_to_token: dict[int, str],
    model: Any,
) -> tuple[int, str]:
    """
    Choose the next token of the parameter name using constrained decoding.
    """

    full_text = context + current

    input_ids = model.encode(full_text)[0].tolist()
    logits = list(model.get_logits_from_input_ids(input_ids))

    for token_id, token_str in id_to_token.items():
        candidate = current + token_str

        if not any(name.startswith(candidate) for name in candidates):
            logits[token_id] = -math.inf

    for token_id in range(len(logits)):
        if token_id not in id_to_token:
            logits[token_id] = -math.inf

    best_token_id = max(range(len(logits)), key=lambda i: logits[i])

    return best_token_id, id_to_token[best_token_id]
