import json
import sys
import os

from typing import Any
from llm_sdk import Small_LLM_Model
from src.constrained_decoding import (
    build_function_context,
    choose_next_function_token,
    generate_number,
    generate_string,
)


def load_functions(path: str) -> list[dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)  # type: ignore[no-any-return]
    except FileNotFoundError:
        print(f"Error: functions definition file not found: {path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in functions definition file: {e}")
        sys.exit(1)


def load_prompts(path: str) -> list[dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)  # type: ignore[no-any-return]
    except FileNotFoundError:
        print(f"Error: input file not found: {path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in input file: {e}")
        sys.exit(1)


def to_number(value: str) -> float | int:
    f = float(value)
    if f.is_integer():
        return int(f)
    return f


def process_prompt(prompt: str, functions: list[dict[str, Any]], id_to_token:
                   dict[int, str], model: Any) -> dict[str, Any]:
    parameters: dict[str, float | int | str] = {}

    candidates = [fn["name"] for fn in functions]

    function_name = ""
    function_context = build_function_context(prompt, functions)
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

    print(f"Processing prompt: {prompt} : {function_name}")

    parameters = {}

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
        if param_type == "number":
            value, _ = generate_number(
                param_context,
                id_to_token,
                model,
            )
            parameters[param_name] = to_number(value)
        elif param_type == "string":
            string_context = param_context + '"'
            value, _ = generate_string(
                string_context,
                id_to_token,
                model,
                )
            value = value.replace('\u0120', ' ').replace('\u00c4\u0142', ' ')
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
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json"
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json"
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json"
    )
    args = parser.parse_args()

    model = Small_LLM_Model()

    vocab_path = model.get_path_to_vocab_file()
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    id_to_token = {token_id: token for token, token_id in vocab.items()}

    functions = load_functions(args.functions_definition)
    prompts = load_prompts(args.input)

    results = []
    for item in prompts:
        result = process_prompt(item["prompt"], functions, id_to_token, model)
        results.append(result)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
