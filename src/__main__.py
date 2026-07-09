import json
from llm_sdk import Small_LLM_Model
from src.constrained_decoding import valid_function_name_tokens

model = Small_LLM_Model()

vocab_path = model.get_path_to_vocab_file()
with open(vocab_path) as f:
    vocab = json.load(f)

id_to_token = {v: k for k, v in vocab.items()}

valid = valid_function_name_tokens("fn_a", id_to_token)
print(f"valid tokens for 'fn_a': {len(valid)}")

for tid in list(valid)[:10]:
    print(f"  token {tid}: '{id_to_token[tid]}'")