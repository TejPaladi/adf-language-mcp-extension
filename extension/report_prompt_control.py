"""Report the prompt-control run: equation input with the word-problem system prompt.

Splits the equation-to-English accuracy drop into two parts:

* prompt effect: equation + ADF prompt  ->  equation + extension prompt
* input effect:  equation + extension prompt  ->  English word problem + extension prompt

Writes ``results/full_1000_agent_equation_prompt_control_T0/README.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "full_1000_agent_equation_vs_english_T0"
CONTROL = ROOT / "results" / "full_1000_agent_equation_prompt_control_T0"
MODELS = ["llama3.2:1b", "llama3.2:3b", "phi4-mini:3.8b", "qwen3.5:4b", "granite4:3b"]


def tag(model: str) -> str:
    return model.replace(":", "-").replace(".", "-")


def load(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data.get("run_status") != "completed" or data["summary"]["records"] != 1000:
        raise SystemExit(f"incomplete run: {path.name}")
    return data


def correct_ids(data: dict) -> set[str]:
    return {a["problem_id"] for a in data["attempts"] if a["outcome"] == "correct"}


def pp(value: float) -> str:
    return f"{value:+.1f} pp"


def main() -> None:
    rows, outcome_rows = [], []
    for model in MODELS:
        upstream = load(BASE / f"agent__equation__ollama__{tag(model)}__T0.json")
        control = load(CONTROL / f"agent__equation-extprompt__ollama__{tag(model)}__T0.json")
        english = load(BASE / f"agent__word-en__ollama__{tag(model)}__T0.json")
        ids = [a["problem_id"] for a in upstream["attempts"]]
        for other in (control, english):
            if [a["problem_id"] for a in other["attempts"]] != ids:
                raise SystemExit(f"problem order differs for {model}")

        up, ctl, en = (d["summary"]["accuracy_percent"] for d in (upstream, control, english))
        fixed = len(correct_ids(control) - correct_ids(upstream))
        broken = len(correct_ids(upstream) - correct_ids(control))
        rows.append(
            f"| `{model}` | {up:.1f}% | {ctl:.1f}% | {pp(ctl - up)} | {en:.1f}% | {pp(en - ctl)} | "
            f"{fixed} / {broken} |"
        )
        s = control["summary"]
        o, agent = s["outcomes"], s["agent"]
        outcome_rows.append(
            f"| `{model}` | {o['correct']} | {o['wrong_answer']} | {o['format_failure']} | "
            f"{agent['max_steps_exceeded']} | {agent['tool_calls']:,} | {agent['no_tool_answers']} | "
            f"{s['average_latency_ms']:,.0f} ms |"
        )

    lines = [
        "# Prompt control: equation input with the word-problem prompt",
        "",
        "The word-problem agent uses a slightly longer system prompt than ADF. This run gives the five MCP agents",
        "the ADF equation input with the word-problem prompt, so the drop from equation to English can be split",
        "into a prompt effect and an input effect. Everything else is unchanged: the same 1,000 problems in the",
        "same order, the same four MCP tools, scorer and 6-step limit, temperature 0.",
        "",
        "| Prompt | Text |",
        "| --- | --- |",
        "| ADF | You are a calculator agent. Use the provided tools for every arithmetic operation, one operation per "
        "tool call. When you have the final result, reply with ONLY the final numerical value, no explanations or "
        "equations. |",
        "| Word problem (this project) | Adds: *The word problem may be written in any provided language. Read it "
        "and determine the arithmetic needed to answer it.* and *Do not calculate an operation yourself.* |",
        "",
        "## Accuracy",
        "",
        "| Model | Equation · ADF prompt | Equation · word-problem prompt | Prompt effect | English · word-problem "
        "prompt | Input effect | Problems fixed / broken by the prompt |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *rows,
        "",
        "Prompt effect = column 3 − column 2. Input effect = column 5 − column 3. The two add up to the full",
        "equation-to-English change reported in [`../full_1000_agent_equation_vs_english_T0/`]"
        "(../full_1000_agent_equation_vs_english_T0/README.md).",
        "",
        "## Outcomes with the word-problem prompt (equation input)",
        "",
        "| Model | Correct | Wrong | Format failure | Step limit | Tool calls | No-tool answers | Mean latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *outcome_rows,
        "",
        "## What this shows",
        "",
        "- For the two strong agents (`granite4:3b`, `qwen3.5:4b`) the prompt change makes no real difference.",
        "  Their drop on English comes from reading the word problem.",
        "- For `phi4-mini:3.8b` and `llama3.2:3b` the longer prompt alone lowers accuracy on equations. Phi-4 Mini",
        "  never makes a real tool call; with the longer prompt it often writes the tool call out as text",
        "  (for example `{\"name\":\"add\",\"parameters\":{\"a\":66.0,\"b\":126.0}}`) instead of an answer.",
        "  Part of these models' English drop is therefore a prompt effect, not a language effect.",
        "- `llama3.2:1b` is near the floor in every condition.",
        "",
        "## Files",
        "",
        "Five JSON files, one per model, with every per-problem outcome, raw output and tool-call count. Produced with",
        "`extension/run_experiment.py --condition author_equation --system-prompt extension`; this page is generated",
        "by `extension/report_prompt_control.py`.",
    ]
    (CONTROL / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
