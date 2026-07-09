import json
import math


def load_function_names(path="data/input/functions_definition.json"):
    with open(path, "r", encoding="utf-8") as f:
        functions = json.load(f)
    return [func["name"] for func in functions]


FUNCTION_NAMES = load_function_names()


def valid_function_name_tokens(current: str, id_to_token: dict[int, str]) -> set[int]:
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


def choose_next_function_token(current, candidates, id_to_token, model):
    """
    Choose the next token while generating a function name.

    Args:
        current: Current partial function name (e.g. "fn_a")
        candidates: List of valid function names
        id_to_token: Dict[token_id, token_string]
        model: Model with a method that returns logits

    Returns:
        (token_id, token_string)
    """

    # Get logits from the model
    logits = model.get_logits(current)

    # Mask invalid tokens
    for token_id, token_str in id_to_token.items():
        candidate = current + token_str

        if not any(name.startswith(candidate) for name in candidates):
            logits[token_id] = -math.inf

    # Pick the highest-scoring remaining token
    best_token_id = max(range(len(logits)), key=lambda i: logits[i])

    return best_token_id, id_to_token[best_token_id]
