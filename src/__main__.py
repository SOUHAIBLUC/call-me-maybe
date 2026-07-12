import json
import os

from llm_sdk import Small_LLM_Model
from src.constrained_decoding import (
    build_function_context,
    choose_next_function_token,
    generate_number,
    generate_string,
)


def load_functions(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_prompts(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def process_prompt(prompt, functions, id_to_token, model):
    # ----------------------------
    # Step 1: Choose the function
    # ----------------------------
    function_context = build_function_context(prompt, functions)

    candidates = [fn["name"] for fn in functions]

    function_name = ""
    while function_name not in candidates:
        _, token_str = choose_next_function_token(
            function_context,
            function_name,
            candidates,
            id_to_token,
            model,
        )
        function_name += token_str

    chosen_fn = next(
        fn for fn in functions if fn["name"] == function_name
    )

    parameters = {}

    # ----------------------------
    # Step 2: Generate parameters
    # ----------------------------
    for param_name, param_info in chosen_fn["parameters"].items():

        param_type = param_info["type"]

        if not parameters:
            param_context = (
                f"User request: {prompt}\n\n"
                "Generate the JSON function call.\n\n"
                f'{{"name":"{function_name}","parameters":{{"{param_name}": '
            )
        else:
            previous = json.dumps(parameters)[1:-1]

            param_context = (
                f"User request: {prompt}\n\n"
                "Generate the JSON function call.\n\n"
                f'{{"name":"{function_name}","parameters":{{'
                f'{previous}, "{param_name}": '
            )

        print("=" * 80)
        print(param_context)
        print("=" * 80)

        if param_type == "number":
            value, _ = generate_number(
                param_context,
                id_to_token,
                model,
            )
            parameters[param_name] = float(value)

        elif param_type == "string":
            value, _ = generate_string(
                param_context,
                id_to_token,
                model,
            )
            parameters[param_name] = value

        else:
            raise ValueError(
                f"Unsupported parameter type: {param_type}"
            )

    return {
        "prompt": prompt,
        "name": function_name,
        "parameters": parameters,
    }


if __name__ == "__main__":
    model = Small_LLM_Model()

    # Load vocabulary
    vocab_path = model.get_path_to_vocab_file()
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    # Convert token -> id into id -> token
    id_to_token = {token_id: token for token, token_id in vocab.items()}

    # Load inputs
    functions = load_functions("data/input/functions_definition.json")
    prompts = load_prompts("data/input/function_calling_tests.json")

    results = []

    for item in prompts:
        result = process_prompt(
            item["prompt"],
            functions,
            id_to_token,
            model,
        )

        results.append(result)
        print(json.dumps(result, indent=2))

    # Ensure output directory exists
    os.makedirs("data/output", exist_ok=True)

    with open(
        "data/output/function_calling_results.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(results, f, indent=2)