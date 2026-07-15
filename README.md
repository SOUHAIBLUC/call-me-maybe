*This project has been created as part of the 42 curriculum by so-ait-l.*

# call_me_maybe

## Description
[explain what the project does in 2-3 sentences]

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
[explain constrained decoding in your own words — what it is, how you implemented it, the state machine for numbers, prefix matching for function names]

## Design Decisions
[explain why you made key choices — why prefix matching, why state machine, why separate context for each parameter]

## Performance Analysis
[mention: 100% valid JSON guaranteed, ~95%+ function selection accuracy, speed depends on prompt length]

## Challenges Faced
[mention: multi-character tokens containing quotes, disk space on 42 machines, empty prompt causing model crash]

## Testing Strategy
[mention what prompts you tested with and what edge cases you covered]

## Resources
- The Illustrated Transformer: https://jalammar.github.io/illustrated-transformer/
- HuggingFace NLP Course: https://huggingface.co/learn/nlp-course
- Qwen3 model: https://huggingface.co/Qwen/Qwen3-0.6B

### AI Usage
[describe how you used AI — for understanding concepts, debugging, not for copying code]