# Prompt control: equation input with the word-problem prompt

The word-problem agent uses a slightly longer system prompt than ADF. This run gives the five MCP agents
the ADF equation input with the word-problem prompt, so the drop from equation to English can be split
into a prompt effect and an input effect. Everything else is unchanged: the same 1,000 problems in the
same order, the same four MCP tools, scorer and 6-step limit, temperature 0.

| Prompt | Text |
| --- | --- |
| ADF | You are a calculator agent. Use the provided tools for every arithmetic operation, one operation per tool call. When you have the final result, reply with ONLY the final numerical value, no explanations or equations. |
| Word problem (this project) | Adds: *The word problem may be written in any provided language. Read it and determine the arithmetic needed to answer it.* and *Do not calculate an operation yourself.* |

## Accuracy

| Model | Equation · ADF prompt | Equation · word-problem prompt | Prompt effect | English · word-problem prompt | Input effect | Problems fixed / broken by the prompt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | 4.5% | 8.6% | +4.1 pp | 9.4% | +0.8 pp | 62 / 21 |
| `llama3.2:3b` | 21.1% | 14.4% | -6.7 pp | 1.6% | -12.8 pp | 31 / 98 |
| `phi4-mini:3.8b` | 66.5% | 23.6% | -42.9 pp | 0.2% | -23.4 pp | 14 / 443 |
| `qwen3.5:4b` | 99.9% | 99.6% | -0.3 pp | 78.2% | -21.4 pp | 1 / 4 |
| `granite4:3b` | 98.2% | 98.9% | +0.7 pp | 82.3% | -16.6 pp | 13 / 6 |

Prompt effect = column 3 − column 2. Input effect = column 5 − column 3. The two add up to the full
equation-to-English change reported in [`../full_1000_agent_equation_vs_english_T0/`](../full_1000_agent_equation_vs_english_T0/README.md).

## Outcomes with the word-problem prompt (equation input)

| Model | Correct | Wrong | Format failure | Step limit | Tool calls | No-tool answers | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | 86 | 220 | 643 | 51 | 1,193 | 134 | 2,453 ms |
| `llama3.2:3b` | 144 | 42 | 814 | 0 | 1,380 | 7 | 3,335 ms |
| `phi4-mini:3.8b` | 236 | 500 | 264 | 0 | 0 | 1000 | 1,237 ms |
| `qwen3.5:4b` | 996 | 1 | 2 | 0 | 1,232 | 2 | 10,752 ms |
| `granite4:3b` | 989 | 8 | 3 | 0 | 1,218 | 1 | 1,975 ms |

## What this shows

- For the two strong agents (`granite4:3b`, `qwen3.5:4b`) the prompt change makes no real difference.
  Their drop on English comes from reading the word problem.
- For `phi4-mini:3.8b` and `llama3.2:3b` the longer prompt alone lowers accuracy on equations. Phi-4 Mini
  never makes a real tool call; with the longer prompt it often writes the tool call out as text
  (for example `{"name":"add","parameters":{"a":66.0,"b":126.0}}`) instead of an answer.
  Part of these models' English drop is therefore a prompt effect, not a language effect.
- `llama3.2:1b` is near the floor in every condition.

## Files

Five JSON files, one per model, with every per-problem outcome, raw output and tool-call count. Produced with
`extension/run_experiment.py --condition author_equation --system-prompt extension`; this page is generated
by `extension/report_prompt_control.py`.
