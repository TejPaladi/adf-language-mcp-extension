# Matched 20-problem comparison across ADF MCP-agent models

## Controlled setup

Each cell uses the same 20 randomly selected SVAMP IDs (seed `798`), temperature `0`, four MCP arithmetic tools, strict ADF numeric scorer, and maximum-step policy. Only the model and input representation/language change.

The five models are the complete local `ollama_agent_models` list from the reused ADF configuration. `qwen2-math:1.5b` is not in this table because the ADF project records it as direct-only: it does not support tool calling.

## Strict answer accuracy

| Model | Equation | English | Arabic | Chinese | French | Russian | Spanish | Hindi | Telugu | UN-language mean | Hindi + Telugu mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | 0% | 5% | 10% | 0% | 0% | 0% | 5% | 5% | 0% | 3.3% | 2.5% |
| `llama3.2:3b` | 20% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `phi4-mini:3.8b` | 75% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `qwen3.5:4b` | 100% | 80% | 35% | 15% | 30% | 35% | 55% | 50% | 30% | 41.7% | 40% |
| `granite4:3b` | 100% | 85% | 45% | 40% | 40% | 50% | 55% | 60% | 65% | 52.5% | 62.5% |

## Agent diagnostics across all 180 attempts per model

Tool-use compliance is the share of attempts that made at least one actual MCP tool call. A tool error is counted separately and can occur after a model attempted a call.

| Model | Correct | Tool-use compliance | Format failures | Wrong answers | API/step failures | Tool errors | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | 5/180 | 97.2% | 123 | 52 | 0 | 53 | 2,880 ms |
| `llama3.2:3b` | 4/180 | 93.3% | 153 | 22 | 1 | 8 | 2,739 ms |
| `phi4-mini:3.8b` | 15/180 | 0% | 147 | 18 | 0 | 0 | 2,399 ms |
| `qwen3.5:4b` | 86/180 | 48.9% | 93 | 1 | 0 | 0 | 10,421 ms |
| `granite4:3b` | 108/180 | 100% | 4 | 68 | 0 | 0 | 1,770 ms |

## What the pilot shows

- Granite and Qwen3.5 both reached 100% on equation input. Granite had the strongest mean across the six UN word-problem languages (52.5%), followed by Qwen3.5 (41.7%).
- Hindi and Telugu were added later with the same translation model and number check. Granite scored 60% in Hindi and 65% in Telugu, higher than in any other non-English language; Qwen3.5 scored 50% and 30%. With 20 problems, one problem is 5 points, so these differences are small.
- Accuracy alone does not describe agent quality. Granite used MCP tools in every attempt with no tool errors. Phi4-mini made no actual tool calls in any of its 180 attempts. Llama models often called tools but frequently violated the final number-only response contract.
- A format failure is not automatically wrong arithmetic. Examples include `ANSWER: 70.0`, a sentence containing the result, or a JSON-looking tool request emitted as plain text rather than as a tool call. The strict scorer rejects all of these, consistently with the reused ADF protocol.

## Limits

This is a preliminary model-behavior pilot, not a language ranking. It uses only 20 problems, and the seven non-English corpora are machine-generated NLLB translations whose numeric literals were validated but whose linguistic quality has not yet been human-reviewed. Model capability and translation quality are therefore confounded. The hosted Groq model was not included; this table deliberately compares the local MCP-agent models from the ADF configuration without requiring an API key.

All 45 raw JSON files in this directory contain the individual outcomes and tool-use traces.
