# Full 1,000-problem direct (no-tool) baseline: equation versus English

## Setup

All five models on the ADF direct-model list answered the same 1,000 corrected SVAMP problems with no tools. Each model received either the equation or the English word problem (body and question). The scorer is the unchanged ADF strict numeric scorer. Each condition was run at temperature 0 and at 0.7.

`qwen3.5:4b` is not on the direct list, so it has no direct run.

## Accuracy

| Model | Equation, T 0 | English, T 0 | Gap, T 0 | Equation, T 0.7 | English, T 0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | 35.0% | 13.1% | +21.9 pp | 29.6% | 10.4% |
| `llama3.2:3b` | 72.2% | 34.2% | +38.0 pp | 72.2% | 31.1% |
| `phi4-mini:3.8b` | 79.7% | 45.7% | +34.0 pp | 78.8% | 43.9% |
| `granite4:3b` | 91.4% | 66.9% | +24.5 pp | 91.7% | 65.8% |
| `qwen2-math:1.5b` | 0.0% | 0.0% | — | 0.0% | 0.0% |

## Outcomes at temperature 0

| Model | Input | Correct | Wrong answer | Format failure | API error | Mean latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | Equation | 350 | 628 | 22 | 0 | 88 ms |
| `llama3.2:1b` | English | 131 | 809 | 60 | 0 | 88 ms |
| `llama3.2:3b` | Equation | 722 | 269 | 9 | 0 | 233 ms |
| `llama3.2:3b` | English | 342 | 563 | 95 | 0 | 318 ms |
| `phi4-mini:3.8b` | Equation | 797 | 200 | 3 | 0 | 198 ms |
| `phi4-mini:3.8b` | English | 457 | 444 | 99 | 0 | 275 ms |
| `granite4:3b` | Equation | 914 | 82 | 4 | 0 | 331 ms |
| `granite4:3b` | English | 669 | 328 | 3 | 0 | 372 ms |
| `qwen2-math:1.5b` | Equation | 0 | 0 | 1000 | 0 | 2,321 ms |
| `qwen2-math:1.5b` | English | 0 | 0 | 997 | 3 | 2,623 ms |

## Qwen 2 Math: right answers in the wrong format

`qwen2-math:1.5b` never replies with only a number. It writes a worked solution and ends with `\boxed{answer}`, so the strict ADF scorer marks every reply as a format failure. As a separate, clearly secondary measure, `extension/report_boxed_answers.py` checks whether the last boxed value is correct. Stored outcomes are not changed.

| Input | Strict score, T 0 | Boxed answer correct, T 0 | Strict score, T 0.7 | Boxed answer correct, T 0.7 |
| --- | ---: | ---: | ---: | ---: |
| Equation | 0.0% | 99.4% | 0.0% | 99.0% |
| English | 0.0% | 93.0% | 0.0% | 91.8% |

The boxed score is not comparable with the strict scores above: it ignores the answer-format rule that every other model is held to. It shows that the math is usually right and the failure is instruction-following.

## Direct versus MCP agent (temperature 0)

The agent numbers come from [`../full_1000_agent_equation_vs_english_T0/`](../full_1000_agent_equation_vs_english_T0/README.md), which uses the same 1,000 problems in the same order.

| Model | Equation, direct | Equation, agent | English, direct | English, agent |
| --- | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | 35.0% | 4.5% | 13.1% | 9.4% |
| `llama3.2:3b` | 72.2% | 21.1% | 34.2% | 1.6% |
| `phi4-mini:3.8b` | 79.7% | 66.5% | 45.7% | 0.2% |
| `granite4:3b` | 91.4% | 98.2% | 66.9% | 82.3% |

## What this shows

- Without tools, every model that followed the answer format was less accurate on English word problems than on equations, by 22 to 38 points.
- Only `granite4:3b` gained from the MCP tools on both inputs. The other three scored lower as agents on both inputs, mainly because of answer-format failures and, for `phi4-mini:3.8b`, because it never called a tool.
- Changing the temperature from 0 to 0.7 moved accuracy by at most 5.4 points (`llama3.2:1b` on equations).

- `qwen2-math:1.5b` scored 0% under the strict rule only because of its answer format; its boxed answers were right 93–99% of the time.

## Files

The 20 JSON files in this folder hold every per-problem outcome, raw model output and timing. They were produced with `extension/run_direct_experiment.py` on a local Ollama install.
