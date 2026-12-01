# ADF Language-to-MCP Extension

**Research question:** If a model gets a math word problem instead of the equation, does it still solve it, and does the language of the problem matter?

This project extends the ADF arithmetic benchmark from *Doing Less with More* (Garimella, Srivastava, and Sheth, 2026). It uses only the 1,000 corrected SVAMP problems. No health data is involved.

## Key findings

- **Word problems cost accuracy.** With the equation, the best agents scored 98–100%. With the English word problem, they scored 78–82%.
- **Other languages cost more.** In a 20-problem pilot, Granite scored 85% in English but 40–55% in Arabic, Chinese, French, Russian and Spanish.
- **Tools help only models that use them well.** As an MCP agent, Granite rose from 66.9% to 82.3% on English. Phi-4 Mini fell from 45.7% to 0.2% because it never called a tool, and Llama 3B fell from 34.2% to 1.6% because of format failures.

## Example

One record from the dataset, in the two forms the model can receive:

| Input | Text the model sees |
| --- | --- |
| Equation (ADF) | `( 8.0 - 7.0 )` |
| Word problem (this project) | "Mary is baking a cake. The recipe calls for 6 cups of flour 8 cups of sugar and 7 cups of salt. She already put in 5 cups of flour. How many more cups of sugar than cups of salt does she need to add now?" |

Both are scored against the same exact answer (`1`). The word problem includes numbers the model must ignore (6 and 5). In the agent setup, four MCP tools (`add`, `subtract`, `multiply`, `divide`) do the arithmetic. The model has to understand the problem, call the tools, and reply with only the number.

## Experiments

| # | Experiment | Input | Models | Problems | Temperature | Results |
| --- | --- | --- | --- | ---: | --- | --- |
| 1 | Smoke test | Equation vs. English | `gpt-oss-20b` (Groq) | 10 | 0.7 | [comparison.md](results/comparison.md) |
| 2 | Full agent run | Equation vs. English | 5 local MCP agents | 1,000 | 0 | [full_1000_agent…](results/full_1000_agent_equation_vs_english_T0/README.md) |
| 3 | Direct baseline | Equation vs. English | 4 local models, no tools | 1,000 | 0 and 0.7 | [full_1000_direct…](results/full_1000_direct_equation_vs_english/README.md) |
| 4 | Language pilot | Equation + 6 languages | 5 local MCP agents | 20 | 0 | [pilot_20…](results/pilot_20_seed798_all_agent_models_T0/README.md) |

Every experiment keeps the problems, the scorer and the step limit fixed. Only the model, the input form or the language changes.

## Results

### Equation vs. English, 1,000 problems (temperature 0)

| Model | Direct, equation | Direct, English | Agent, equation | Agent, English |
| --- | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | 35.0% | 13.1% | 4.5% | 9.4% |
| `llama3.2:3b` | 72.2% | 34.2% | 21.1% | 1.6% |
| `phi4-mini:3.8b` | 79.7% | 45.7% | 66.5% | 0.2% |
| `qwen3.5:4b` | not run | not run | **99.9%** | 78.2% |
| `granite4:3b` | 91.4% | 66.9% | 98.2% | **82.3%** |

`qwen3.5:4b` is agent-only in the ADF setup, so it has no direct run.

### Six languages, 20-problem pilot (MCP agent, temperature 0)

| Model | Equation | English | Arabic | Chinese | French | Russian | Spanish | Language mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | 0% | 5% | 10% | 0% | 0% | 0% | 5% | 3.3% |
| `llama3.2:3b` | 20% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `phi4-mini:3.8b` | 75% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| `qwen3.5:4b` | 100% | 80% | 35% | 15% | 30% | 35% | 55% | 41.7% |
| `granite4:3b` | 100% | 85% | 45% | 40% | 40% | 50% | 55% | **52.5%** |

The same 20 problems (seed 798) are used in every column, so one problem is 5 points. "Language mean" averages the six word-problem languages.

## Languages

The six official UN languages: **English** (original), **Arabic**, **Chinese** (Simplified), **French**, **Russian** and **Spanish**.

Each problem was translated once, before evaluation, with NLLB. The loader rejects any translation that adds, drops or changes a number. The translations have not yet been reviewed by a person.

## Models

| Model | Size | Direct (no tools) | MCP agent | Notes |
| --- | ---: | :---: | :---: | --- |
| `llama3.2:1b` | 1B | yes | yes | Weak in both setups; many tool errors |
| `llama3.2:3b` | 3B | yes | yes | Calls tools but often breaks the answer format |
| `phi4-mini:3.8b` | 3.8B | yes | yes | Never called a tool as an agent |
| `granite4:3b` | 3B | yes | yes | Best agent; called tools in every attempt |
| `qwen3.5:4b` | 4B | — | yes | Agent-only in ADF; slowest (8–10 s per problem) |
| `qwen2-math:1.5b` | 1.5B | not run yet | — | Rejects tool calls, so direct-only in ADF |
| `openai/gpt-oss-20b` | 20B | — | smoke test | Hosted on Groq; 10-problem test only |

The model lists are taken unchanged from the ADF configuration (`upstream_adf/code/config_llm.json`). All local models run through Ollama.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull granite4:3b        # pull each local model you plan to run
```

Local models need no API key. For the Groq model, set `GROQ_API_KEY` in your terminal only and never commit it.

## Run

Start the calculator server in one terminal:

```bash
cd upstream_adf/code && python mcp_server.py
```

From the repo root, in a second terminal:

```bash
# MCP agent, 10 problems
python extension/run_experiment.py --condition language_extension \
  --provider ollama --model granite4:3b --temperature 0 --limit 10

# Direct baseline, no tools
python extension/run_direct_experiment.py --condition language_extension \
  --provider ollama --model granite4:3b --temperature 0 --limit 10

# Compare two matching runs
python extension/compare_results.py run_a.json run_b.json --output results/comparison.md

# Offline tests
python -m unittest discover -s tests -v
```

The comparison scripts refuse to combine runs that differ in model, temperature, tools or problem IDs.

## Repository layout

```text
upstream_adf/   unchanged ADF code and data (MIT license)
extension/      word-problem agent, direct baseline, runners and reports
data/           fixed translations, with review status in metadata
results/        saved runs and one report per experiment
tests/          offline tests
```

## Limitations

- The language pilot uses only 20 problems, and its machine translations are unreviewed, so model skill and translation quality are mixed together.
- Temperature 0 makes runs repeatable but gives one answer per problem.
- A "format failure" can contain the right number (for example `ANSWER: 70.0`). The strict ADF scorer counts it as wrong.
- These numbers should not be compared with the ADF paper's unless the model, temperature and scoring match.

## Citation

1. R. Garimella, B. Srivastava, and A. Sheth. *Doing Less with More: A First-Principles Exploration of the Suitability of Agentic Computing over Alternative Architectural Choices.* arXiv:2610.23921, 2026. Code: <https://github.com/Ritvik-G/adf>
2. A. Patel, S. Bhattamishra, and N. Goyal. *Are NLP Models really able to Solve Simple Math Word Problems?* NAACL, 2021. (SVAMP dataset)

`upstream_adf/` is an unchanged copy of the ADF code (MIT license). See [NOTICE.md](NOTICE.md).
