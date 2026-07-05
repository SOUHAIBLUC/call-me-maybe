import json


def load_functions(path: str) -> list:
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    functions = load_functions("data/input/functions_definition.json")
    for fn in functions:
        print(fn.get("name") or fn.get("prompt"))
