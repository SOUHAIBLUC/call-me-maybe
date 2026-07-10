import json
from llm_sdk import Small_LLM_Model
from src.constrained_decoding import valid_function_name_tokens
from src.constrained_decoding import choose_next_function_token


def load_functions(path: str) -> list:
    with open(path) as f:
        return json.load(f)


model = Small_LLM_Model()

vocab_path = model.get_path_to_vocab_file()
with open(vocab_path) as f:
    vocab = json.load(f)

id_to_token = {v: k for k, v in vocab.items()}

valid = valid_function_name_tokens("fn_a", id_to_token)
print(f"valid tokens for 'fn_a': {len(valid)}")

for tid in list(valid)[:10]:
    print(f"  token {tid}: '{id_to_token[tid]}'")

functions = load_functions("data/input/functions_definition.json")

candidates = [fn["name"] for fn in functions]

prompt = "What is the sum of 2 and 3?"
current = ""
for _ in range(20):
    token_id, token_str = choose_next_function_token(
        prompt, current, candidates, id_to_token, model
    )
    current += token_str
    print(f"added '{token_str}' → current: '{current}'")
    if current in candidates:
        print(f"done! function name: '{current}'")
        break
