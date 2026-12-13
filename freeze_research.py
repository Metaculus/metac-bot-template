"""Freeze one research report per question, so prompt changes can be compared
on exactly the same news.

Each run of an Exa version writes different search queries and reads different
articles, so the same version scored 0.204 and 0.227 on the dev set. A "+frozen"
version (e.g. claude_sub_exa_v2+frozen) skips the search and reads the research
stored here instead, so two frozen versions differ only in their prompt. It
also makes reruns free of Exa fees.

The research is taken from forecasts already in backtest_results/forecasts.jsonl:
the "# RESEARCH" section of each stored report. The report shifts headings down a
level and trims indentation, so the text is not byte-for-byte what that run's
forecaster read, but the articles are the same, and every frozen version reads
the same text.

Usage:
    uv run python freeze_research.py                       # claude_sub_exa_v2, dev split
    uv run python freeze_research.py --from-version news_exa_v2 --split dev
"""

import argparse
import json
import re
from pathlib import Path

from compare_versions import RESULTS_FILE, load_pool

FROZEN_FILE = Path("backtest_results/frozen_research.json")
RESEARCH_SECTION = re.compile(
    r"^# RESEARCH\n## Report 1 Research\n(.*)\n# FORECASTS\n", re.S | re.M
)


def load_frozen() -> dict[str, dict]:
    """{"<question id>|<freeze date>": {"research": ..., "from_version": ...}}"""
    if FROZEN_FILE.exists():
        return json.loads(FROZEN_FILE.read_text())
    return {}


def frozen_key(question_id: str, freeze_date: str) -> str:
    return f"{question_id}|{freeze_date}"


def main_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-version", default="claude_sub_exa_v2", help="stored version to take the research from")
    parser.add_argument("--question-set", default="balanced")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    if args.split == "test":
        print("Note: the test set is meant to be scored only once; freezing it is for a final score only.")

    split = args.split if args.question_set == "balanced" else None
    questions = load_pool(args.question_set, split)
    wanted = {(q["id"], q["freeze_date"]) for q in questions}

    frozen = load_frozen()
    added = 0
    for line in RESULTS_FILE.read_text().splitlines():
        record = json.loads(line)
        key = (record["question_id"], record["as_of"])
        if record["version"] != args.from_version or key not in wanted:
            continue
        match = RESEARCH_SECTION.search(record["reasoning"])
        if not match:
            print(f"  no research section in the report for {key[0]}; skipped")
            continue
        research = match.group(1).strip()
        if "truncated" in record["reasoning"][-200:]:
            print(f"  report for {key[0]} was truncated; skipped")
            continue
        k = frozen_key(*key)
        if k not in frozen:
            frozen[k] = {"research": research, "from_version": args.from_version}
            added += 1
    have = sum(frozen_key(*key) in frozen for key in wanted)
    FROZEN_FILE.write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n")
    print(f"Added {added}; {have} of {len(wanted)} questions now have frozen research in {FROZEN_FILE}")


if __name__ == "__main__":
    main_cli()
