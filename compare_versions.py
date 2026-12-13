"""Score bot versions on forecasting questions that have already resolved.

Usage:
    uv run python compare_versions.py                  # 50 questions, model_alone vs baselines
    uv run python compare_versions.py --n 100
    uv run python compare_versions.py --n all
    uv run python compare_versions.py --versions model_alone news_exa
    uv run python compare_versions.py --versions news_exa@high claude_sub@max   # reasoning effort
    uv run python compare_versions.py --question-set 2026-07-19   # an earlier window

Window: which ForecastBench question set to use (its date; questions are frozen
about two weeks earlier). Set it with --question-set or the BACKTEST_QUESTION_SET
environment variable (e.g. in .env); default 2026-10-25. An earlier set means
longer forecasts (more time between freeze and resolution), but the freeze date
must be after the model's training cutoff, or the model may know the answers.

Data: ForecastBench (https://www.forecastbench.org, CC BY-SA 4.0). The first run
downloads the full question set and its resolution set into data/forecastbench/raw/
(not committed) and keeps every market question that resolved yes or no in
data/forecastbench/questions_<date>.json (committed, so the team scores the same
questions). Later runs reuse that file and download nothing.

Sampling: the pool is shuffled once with --seed and the first --n questions are
used, so with the same seed a larger --n always contains the smaller sample.

Forecasts: every LLM forecast is appended to backtest_results/forecasts.jsonl and
never made twice, so re-running only costs money for questions not yet forecast.
Nothing is posted to Metaculus.

The bot is told that "today" is the question's freeze date (when the market
price was recorded), so it reasons as of that day.
"""

import argparse
import asyncio
import json
import logging
import math
import os
import random
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None  # Windows has no fcntl; concurrent writes are unlocked there

import main  # loads .env and registers model prices
from forecasting_tools import BinaryQuestion

FORECASTBENCH_URL = "https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets/main/datasets"
MARKET_SOURCES = {"polymarket", "kalshi", "metaculus", "manifold", "infer"}
DATA_DIR = Path("data/forecastbench")
RESULTS_FILE = Path("backtest_results/forecasts.jsonl")
BASELINES = ["always_50", "market"]
# Training cutoff of each version's model, where known. A forecast frozen on or
# before it may use knowledge of the outcome.
_AGY_MODEL = os.getenv("AGY_MODEL") or os.getenv("GEMINI_CLI_MODEL") or "gemini-4-neon-medium"
TRAINING_CUTOFFS = {
    "claude_sub": "2026-06-30",
    "claude_sub_nosq": "2026-06-30",
    "claude_sub_exa": "2026-06-30",
    "claude_sub_exa_v2": "2026-06-30",
    "claude_sub_exa_v3": "2026-06-30",
    "claude_sub_exa_v4": "2026-06-30",
    **(
        {
            "gemini_sub": "2026-06-30",
            "gemini_sub_exa": "2026-06-30",
            "gemini_sub_exa_v2": "2026-06-30",
            "gemini_sub_exa_v3": "2026-06-30",
            "gemini_sub_exa_v4": "2026-06-30",
        }
        if _AGY_MODEL.startswith("claude-sonnet-5-5")
        else {}
    ),
}  # Claude Sonnet 5.5: June 2026

logger = logging.getLogger("compare_versions")


def download_json(folder: str, name: str) -> dict:
    path = DATA_DIR / "raw" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{FORECASTBENCH_URL}/{folder}/{name}"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_pool(set_date: str, split: str | None = None) -> list[dict]:
    """All market questions of one ForecastBench set that resolved yes (1) or no (0).
    "balanced" is our own set (build_balanced_set.py); `split` picks dev or test."""
    if set_date == "balanced":
        questions = json.loads((DATA_DIR / "questions_balanced.json").read_text(encoding="utf-8"))["questions"]
        return [q for q in questions if split is None or q["split"] == split]
    pool_file = DATA_DIR / f"questions_{set_date}.json"
    if pool_file.exists():
        return json.loads(pool_file.read_text(encoding="utf-8"))["questions"]
    pool = resolved_markets(set_date)
    pool_file.write_text(
        json.dumps(
            {
                "source": f"ForecastBench question set {set_date} (https://www.forecastbench.org)",
                "license": "CC BY-SA 4.0",
                "questions": pool,
            },
            indent=1,
        )
    )
    print(f"Saved {len(pool)} resolved yes/no market questions to {pool_file}")
    return pool


def resolved_markets(set_date: str) -> list[dict]:
    """The market questions of one ForecastBench set that resolved yes or no."""
    question_set = download_json("question_sets", f"{set_date}-llm.json")
    resolution_set = download_json("resolution_sets", f"{set_date}_resolution_set.json")
    outcomes = {
        (r["source"], str(r["id"])): r
        for r in resolution_set["resolutions"]
        if r["source"] in MARKET_SOURCES and r["resolved"] and r["resolved_to"] in (0, 1)
    }
    pool = []
    for q in question_set["questions"]:
        resolution = outcomes.get((q["source"], str(q["id"])))
        if resolution is None:
            continue
        try:
            market_price = float(q["freeze_datetime_value"])
        except (TypeError, ValueError):
            continue
        pool.append(
            {
                "id": f"{q['source']}:{q['id']}",
                "source": q["source"],
                "question": q["question"],
                "background": q["background"],
                "resolution_criteria": q["market_info_resolution_criteria"] or q["resolution_criteria"],
                "url": q["url"],
                "freeze_date": q["freeze_datetime"][:10],
                "market_price": market_price,
                "outcome": int(resolution["resolved_to"]),
                "resolution_date": resolution["resolution_date"],
            }
        )
    pool.sort(key=lambda q: q["id"])
    return pool


def load_cache() -> dict[tuple[str, str], dict]:
    cache = {}
    if RESULTS_FILE.exists():
        for line in RESULTS_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                cache[(record["version"], record["question_id"], record["as_of"])] = record
    return cache


async def forecast_missing(version: str, questions: list[dict], cache: dict, batch_size: int) -> float:
    """Forecast the questions this version has no cached forecast for. Returns the cost."""
    # keyed by freeze date too: the same market can be in several question sets
    todo = [q for q in questions if (version, q["id"], q["freeze_date"]) not in cache]
    print(f"{version}: {len(questions) - len(todo)} cached, {len(todo)} to forecast")
    if not todo:
        return 0.0
    base, _ = main.split_version(version)
    cutoff = TRAINING_CUTOFFS.get(base)
    if cutoff is None:
        print(f"  Note: {version}'s model has no known training cutoff; make sure it is before the freeze dates.")
    elif any(q["freeze_date"] <= cutoff for q in todo):
        print(
            f"  Warning: {version}'s model was trained up to {cutoff}, on or after some freeze dates "
            "here, so it may know those outcomes. Use a later --question-set."
        )
    if base == "news":
        print(
            "  Warning: the news search is not limited to before the freeze date "
            "(Perplexity's date filter has no effect through OpenRouter), "
            "so this score is optimistic."
        )
    bot = main.make_bot(version.split("#")[0], publish_to_metaculus=False, folder_to_save_reports_to=None)
    bot.market_prices = {q["question"]: q["market_price"] for q in questions}  # used only by "+market"
    if bot.use_frozen_research:
        from freeze_research import frozen_key, load_frozen  # imports this module

        frozen = load_frozen()
        bot.frozen_research = {
            q["question"]: frozen[frozen_key(q["id"], q["freeze_date"])]["research"]
            for q in questions
            if frozen_key(q["id"], q["freeze_date"]) in frozen
        }
        missing = [q for q in todo if q["question"] not in bot.frozen_research]
        if missing:
            print(f"  {len(missing)} questions have no frozen research (run freeze_research.py); they will fail and be skipped.")
    bot.skip_previously_forecasted_questions = False
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    cost = 0.0
    todo.sort(key=lambda q: q["freeze_date"])
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        records = []
        for freeze_date in sorted({q["freeze_date"] for q in batch}):
            same_day = [q for q in batch if q["freeze_date"] == freeze_date]
            bot.today_override = freeze_date
            reports = await bot.forecast_questions(
                [
                    BinaryQuestion(
                        question_text=q["question"],
                        background_info=q["background"],
                        resolution_criteria=q["resolution_criteria"],
                        fine_print="",
                        page_url=q["url"],
                    )
                    for q in same_day
                ],
                return_exceptions=True,
            )
            for q, report in zip(same_day, reports):
                if isinstance(report, BaseException):
                    print(f"  failed: {q['id']}: {report.__class__.__name__}")
                    continue
                cost += report.price_estimate or 0.0
                records.append(
                    {
                        "version": version,
                        "question_id": q["id"],
                        "probability": float(report.prediction),
                        "as_of": freeze_date,
                        "cost": report.price_estimate,
                        "made_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "reasoning": report.explanation,
                    }
                )
        with RESULTS_FILE.open("a", encoding="utf-8") as f:
            # Lock on POSIX, so two runs at once never interleave their lines.
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_EX)
            for record in records:
                f.write(json.dumps(record) + "\n")
                cache[(version, record["question_id"], record["as_of"])] = record
        print(f"  {min(start + batch_size, len(todo))}/{len(todo)} done, cost so far ${cost:.3f}")
    return cost


def _log_loss(p: float, y: int) -> float:
    p = max(0.01, min(0.99, p))
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def _ece(pairs: list[tuple[float, int]], bins: int = 5) -> float:
    """Expected calibration error across equal-width probability bins."""
    if not pairs:
        return 0.0
    total = len(pairs)
    err = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        bucket = [
            (p, y)
            for p, y in pairs
            if (lo <= p < hi) or (i == bins - 1 and p == hi)
        ]
        if bucket:
            avg_p = sum(p for p, _ in bucket) / len(bucket)
            avg_y = sum(y for _, y in bucket) / len(bucket)
            err += (len(bucket) / total) * abs(avg_p - avg_y)
    return err


def _bootstrap_diff_ci(
    diffs: list[float], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% paired bootstrap confidence interval for mean(diffs)."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def print_scores(
    versions: list[str],
    questions: list[dict],
    cache: dict,
    show_calibration: bool = False,
) -> None:
    def probability(version: str, q: dict) -> float | None:
        if version == "always_50":
            return 0.5
        if version == "market":
            return q["market_price"]
        record = cache.get((version, q["id"], q["freeze_date"]))
        return record["probability"] if record else None

    # Score every version on the same questions: those all of them have a forecast for.
    scored = [q for q in questions if all(probability(v, q) is not None for v in versions)]
    if not scored:
        print("\nNo questions have forecasts for all requested versions.")
        return

    yes = sum(q["outcome"] for q in scored)
    yes_rate = yes / len(scored)
    mkt_briers = [(q["market_price"] - q["outcome"]) ** 2 for q in scored]
    mkt_brier = sum(mkt_briers) / len(scored)

    print(
        f"\nScores on {len(scored)} shared questions "
        f"({yes} resolved yes, base rate {yes_rate:.2f}). Lower is better."
    )
    print(
        f"{'version':<26}{'Brier':>8}{'vs mkt':>9}{'Log':>8}{'ECE':>8}{'Avg p':>8}  95% CI vs mkt"
    )
    for version in versions:
        pairs = [(probability(version, q), q["outcome"]) for q in scored]
        briers = [(p - y) ** 2 for p, y in pairs]
        brier = sum(briers) / len(scored)
        vs_mkt = brier - mkt_brier
        log_score = sum(_log_loss(p, y) for p, y in pairs) / len(scored)
        ece = _ece(pairs)
        avg_p = sum(p for p, _ in pairs) / len(scored)
        if version == "market" or len(scored) < 5:
            ci_str = ""
        else:
            lo, hi = _bootstrap_diff_ci([b - m for b, m in zip(briers, mkt_briers)])
            ci_str = f"[{lo:+.3f}, {hi:+.3f}]"
        print(
            f"{version:<26}{brier:>8.4f}{vs_mkt:>+9.4f}{log_score:>8.4f}{ece:>8.4f}{avg_p:>8.3f}  {ci_str}"
        )

    if show_calibration:
        bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
        for version in versions:
            if version == "always_50":
                continue
            print(f"\nCalibration ({version}):")
            pairs = [(probability(version, q), q["outcome"]) for q in scored]
            for lo, hi in bins:
                sub = [(p, y) for p, y in pairs if lo <= p < hi]
                if sub:
                    ap = sum(p for p, _ in sub) / len(sub)
                    ay = sum(y for _, y in sub) / len(sub)
                    print(f"  [{lo:.1f}, {min(hi, 1.0):.1f}]: n={len(sub):3d}  avg_pred={ap:.2f}  actual_yes={ay:.2f}")


def main_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", default="50", help="number of questions, or 'all' (default 50)")
    parser.add_argument(
        "--split", choices=["dev", "test"], default="dev",
        help="with --question-set balanced: dev (to try ideas on) or test (final scores only); default dev",
    )
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (default 0)")
    parser.add_argument(
        "--question-set", default=os.getenv("BACKTEST_QUESTION_SET", "2026-10-25"),
        help="ForecastBench set date (default: $BACKTEST_QUESTION_SET, else 2026-10-25)",
    )
    parser.add_argument(
        "--versions", nargs="+", type=main.version_arg, default=["model_alone"],
        help="LLM versions to compare with the baselines, optionally with @effort, e.g. news_exa@high (default: model_alone)",
    )
    parser.add_argument("--batch-size", type=int, default=5, help="questions forecast at once (default 5)")
    parser.add_argument(
        "--cached-only", action="store_true",
        help="only score forecasts already in backtest_results/forecasts.jsonl (makes no API calls)",
    )
    parser.add_argument(
        "--calibration", action="store_true",
        help="also print a 5-bin calibration table for each version",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    split = args.split if args.question_set == "balanced" else None
    pool = load_pool(args.question_set, split)
    shuffled = pool[:]
    random.Random(args.seed).shuffle(shuffled)
    n = len(pool) if args.n == "all" else min(int(args.n), len(pool))
    questions = shuffled[:n]
    print(f"Question set {args.question_set}{' (' + split + ')' if split else ''}: using {n} of {len(pool)} resolved questions (seed {args.seed})")

    cache = load_cache()
    if not args.cached_only:
        total_cost = 0.0
        for version in args.versions:
            total_cost += asyncio.run(forecast_missing(version, questions, cache, args.batch_size))
        print(f"New forecasts cost ${total_cost:.3f} (tracked tokens; search fees not included, Exa is about $0.021 per question for v2, $0.012 for news_exa)")
    print_scores(BASELINES + args.versions, questions, cache, show_calibration=args.calibration)


if __name__ == "__main__":
    main_cli()
