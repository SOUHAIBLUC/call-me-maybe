import json
import math


def load_function_names(path="data/input/functions_definition.json"):
    with open(path, "r", encoding="utf-8") as f:
        functions = json.load(f)
    return [func["name"] for func in functions]


FUNCTION_NAMES = load_function_names()


def valid_function_name_tokens(current: str, id_to_token:
                               dict[int, str]) -> set[int]:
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


def build_function_context(prompt, functions):
    """
    Build the static prompt that describes the available functions.
    This only needs to be called once before decoding begins.
    """
    context = "Available functions:\n"

    for fn in functions:
        context += f"- {fn['name']}: {fn['description']}\n"

    context += (
        f"\nUser request: {prompt}\n"
        'Which function should be called? {"name": "'
    )

    return context


def choose_next_function_token(
    context,
    current,
    candidates,
    id_to_token,
    model,
):
    """
    Choose the next token of the function name using constrained decoding.
    """

    # Append the partial function name generated so far.
    full_text = context + current

    # Get logits from the model.
    input_ids = model.encode(full_text)[0].tolist()
    logits = list(model.get_logits_from_input_ids(input_ids))

    # Mask invalid tokens.
    for token_id, token_str in id_to_token.items():
        candidate = current + token_str

        if not any(name.startswith(candidate) for name in candidates):
            logits[token_id] = -math.inf

    # Mask token IDs that aren't in the vocabulary mapping.
    for token_id in range(len(logits)):
        if token_id not in id_to_token:
            logits[token_id] = -math.inf

    # Select the highest-scoring valid token.
    best_token_id = max(range(len(logits)), key=lambda i: logits[i])

    return best_token_id, id_to_token[best_token_id]


def choose_next_parameter_token(
    context,
    current,
    candidates,
    id_to_token,
    model,
):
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