"""Secondary score for qwen2-math: is the last \\boxed{...} value correct?

The ADF strict scorer needs a reply that is only a number. ``qwen2-math:1.5b``
always writes a worked solution ending in ``\\boxed{answer}``, so it scores 0%
under that rule. This script reports, separately, how often the boxed value is
right. It does not change any stored outcome.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "full_1000_direct_equation_vs_english"
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def boxed_correct(attempt: dict) -> bool:
    matches = BOXED.findall(attempt.get("raw_result") or "")
    if not matches:
        return False
    try:
        value = float(matches[-1].replace(",", "").replace("$", "").strip())
    except ValueError:
        return False
    return abs(value - float(attempt["gold_answer"])) < 1e-4


def main(pattern: str = "*qwen2-math*.json") -> None:
    print("| File | Strict score | Boxed answer correct |")
    print("| --- | ---: | ---: |")
    for path in sorted(FOLDER.glob(pattern)):
        data = json.loads(path.read_text())
        attempts = data["attempts"]
        boxed = sum(boxed_correct(a) for a in attempts) / len(attempts) * 100
        print(f"| `{path.name}` | {data['summary']['accuracy_percent']:.1f}% | {boxed:.1f}% |")


if __name__ == "__main__":
    main(*sys.argv[1:])
