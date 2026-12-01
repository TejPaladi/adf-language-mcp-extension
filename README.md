# ADF Language-to-MCP Extension

**Question:** If a model gets a math word problem instead of the equation, does it still solve it, and does the language of the problem matter?

This extends the ADF benchmark (Garimella, Srivastava, and Sheth, 2026). It uses only the 1,000 corrected SVAMP problems. No health data.

## Example

A made-up example (not a dataset record) showing the same problem in two forms:

| Input | Text the model sees |
| --- | --- |
| Equation (upstream) | `Equation: 5 + 3 = x` |
| Word problem (this repo) | "Sam had 5 apples and got 3 more. How many does he have now?" |

Both are scored against the same exact `Answer` (here, `8`).

## What is tested

| Condition | Model gets | Tools |
| --- | --- | --- |
| `author_equation` | the equation | MCP agent or none |
| `language_extension` | the word problem | MCP agent or none |

The word problem can be English, or one fixed translation into Arabic, Chinese, French, Russian, or Spanish. The four MCP tools (`add`, `subtract`, `multiply`, `divide`) do the arithmetic. The model only has to understand the problem and call them.

## Results

- **Pilot (20 problems, six languages, all five agent models):** [results/pilot_20_seed798_all_agent_models_T0](results/pilot_20_seed798_all_agent_models_T0/README.md). Preliminary.
- **Full English run (1,000 problems, five agent models):** [results/full_1000_agent_equation_vs_english_T0](results/full_1000_agent_equation_vs_english_T0/README.md).

Translations are machine-generated and still need human review.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Local models need no API key. Pull the ones you need:

```bash
ollama pull granite4:3b
```

For the hosted Groq model, set the key in your terminal only. Never commit it:

```bash
export GROQ_API_KEY='your-key'
```

## Run

Start the calculator server in one terminal:

```bash
cd upstream_adf/code && python mcp_server.py
```

In another terminal, from the repo root, run 10 problems first:

```bash
python extension/run_experiment.py --condition language_extension \
  --provider ollama --model granite4:3b --temperature 0 --limit 10
```

Compare two matching runs:

```bash
python extension/compare_results.py run_a.json run_b.json --output results/comparison.md
```

The comparison refuses runs with different models, temperatures, tools, or problem IDs.

Tests:

```bash
python -m unittest discover -s tests -v
```

## Repo layout

```text
upstream_adf/   unchanged ADF code and data (MIT, see its LICENSE)
extension/      my word-problem agent, direct baseline, and runners
data/           fixed translations, with review status in metadata
results/        saved runs and reports
tests/          offline tests
```

## Limits

- A wrong answer can come from understanding the problem, choosing tools, or formatting. The tools do the arithmetic, so they are not the cause.
- Translation errors are a separate risk. The loader rejects translations that change a number.
- Don't compare these numbers with the paper's numbers unless model, temperature, and scoring match.

## Citation

1. R. Garimella, B. Srivastava, and A. Sheth. *Doing Less with More: A First-Principles Exploration of the Suitability of Agentic Computing over Alternative Architectural Choices.* arXiv:2610.23921, 2026. Code: <https://github.com/Ritvik-G/adf>
2. A. Patel, S. Bhattamishra, and N. Goyal. *Are NLP Models really able to Solve Simple Math Word Problems?* NAACL, 2021. (SVAMP dataset)

`upstream_adf/` is an unchanged copy of the ADF code (MIT license). See [NOTICE.md](NOTICE.md).
