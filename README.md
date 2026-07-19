*This project has been created as part of the 42 curriculum by so-ait-l.*

# call_me_maybe

## Description
This project implements a **function calling system** for Large Language Models (LLMs).
Given a natural language prompt like "What is the sum of 2 and 3?", instead of returning
the answer directly, the system identifies the correct function to call and extracts its
arguments in structured JSON format:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2.0, "b": 3.0}
}
```

The core challenge is reliability: small models like Qwen3-0.6B fail to produce valid
JSON roughly 70% of the time when prompted directly. This project solves that using
**constrained decoding** — a technique that guides the model token by token, only
allowing tokens that maintain valid JSON structure and schema compliance.
## Instructions

### Installation
```bash
git clone <your_repo>
cd call_me_maybe
uv sync
```

### Usage
```bash
uv run python -m src
uv run python -m src --functions_definition data/input/functions_definition.json --input data/input/function_calling_tests.json --output data/output/function_calling_results.json
```

## Algorithm Explanation

Constrained decoding guides the model token by token toward a valid output, instead of
letting it generate freely and hoping for correct JSON.

At each generation step:
1. The model produces logits (probability scores) for every token in its vocabulary (~151,000 tokens)
2. We identify which tokens are valid given the current state
3. Invalid tokens are set to -infinity so the model never picks them
4. The model picks the best remaining token

The implementation has two main mechanisms:

**Prefix matching** — used for function names and parameter names. Given the available
function names and what has been generated so far (e.g. `"fn_"`), only tokens that
continue a valid candidate are allowed. This works exactly like tab-completion in a terminal.

**State machine** — used for values. Numbers have states: `START → INTEGER → DECIMAL_POINT → DECIMAL → DONE`.
Strings have states: `STRING_START → STRING → DONE`. Each state defines exactly which
tokens are valid next, and the chosen token determines the next state.

Together these guarantee 100% valid JSON output regardless of model size.

## Design Decisions

- **Separate state machines for numbers and strings** — each type has different rules,
  so keeping them separate makes the code cleaner and easier to debug.

- **Context includes function descriptions** — when selecting a function, the prompt
  sent to the model includes all function names and descriptions so it can make an
  informed choice rather than guessing.

- **Opening quote passed in context for strings** — instead of generating the opening
  `"` as a token, it's included in the context. This avoids multi-character token issues
  where the tokenizer might combine the quote with the first word.

- **Max token limit for strings** — prevents infinite loops on complex string values.

## Performance Analysis

- **JSON validity**: 100% — constrained decoding guarantees every output is parseable
- **Function selection accuracy**: ~95%+ on simple prompts, lower on ambiguous ones
- **Speed**: roughly 5-30 seconds per prompt depending on number of parameters and string length
- **Moulinette score**: 6/11 on private test set — failures mainly due to model quality limitations of Qwen3-0.6B on complex prompts

## Challenges Faced

- **Disk space on 42 machines**: space was not enguf and had to use thegoingfree after that i run to the problem of the cash so i had to exportet too to the tmp of the machine
- **Multi-character tokens**: The tokenizer does not always split strings into individual characters. Instead of producing separate tokens such as ", john, and ", it may generate a single token like "john" or a token ending with a quote such as john". My original string state machine expected the opening and closing quotation marks to be separate tokens, causing decoding to fail or become stuck. I fixed this by allowing tokens that start with " in the STATE_STRING_START state and allowing tokens that end with " in the STATE_STRING state. This makes the decoder compatible with both single-character and multi-character tokenizer outputs.
- **Empty prompt crash**: During constrained decoding, the partially generated output (current) is initially an empty string. Some of the decoding logic assumed that at least one token had already been generated, leading to failures when checking prefixes or building the decoding context. I fixed this by explicitly handling the empty current case and ensuring that the first decoding step uses the initial context correctly before any generated text has been appended. This prevents crashes at the beginning of generation.
- **Unicode artifacts**: Many tokenizers, including Qwen's, use special Unicode markers to represent whitespace. For example, the token Ġhello represents " hello" rather than the literal characters Ġhello. When these raw token strings were concatenated directly, the generated output sometimes contained unwanted Unicode artifacts such as Ġ. I fixed this by cleaning token strings before appending them to the generated output, replacing tokenizer-specific whitespace markers with normal spaces so that the final JSON contains clean, human-

## Testing Strategy
The implementation was tested using the provided function-calling prompts as well as additional manual prompts to verify both function selection and parameter generation. Tests included numeric parameters (e.g., "What is the sum of 2 and 3?") and string parameters (e.g., "Greet john"). Edge cases included partially generated function names during constrained decoding, multi-character tokenizer outputs containing quotation marks, empty decoding states at the beginning of generation, and tokenizer-specific Unicode whitespace tokens. The generated JSON was checked to ensure that function names, parameter values, and overall JSON structure were valid.

## Resources
The Illustrated Transformer: https://jalammar.github.io/illustrated-transformer/
HuggingFace NLP Course: https://huggingface.co/learn/nlp-course
Qwen3 model: https://huggingface.co/Qwen/Qwen3-0.6B

### AI Usage
AI was used as a learning and debugging assistant throughout the project. It was used to better understand transformer models, tokenization, logits, and constrained decoding, as well as to discuss implementation ideas, identify bugs, and explain unexpected model behavior. The implementation, testing, debugging, and integration of the constrained decoding algorithm into the project were completed and verified by me, with AI serving as a tool for explanation and troubleshooting rather than simply copying complete solutions.
