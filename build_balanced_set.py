"""Build data/forecastbench/questions_balanced.json: a fair, balanced question
set for backtests, split into dev (to try ideas on) and test (final scores).

Why: one ForecastBench set is dominated by the elections of one night, which
move together, and repeats the same event (both parties of one race, or one
quantity at several thresholds). This set:

1. pools the ForecastBench sets whose questions were frozen after gpt-6-luna's
   release (22 September 2026), so no model can know the outcomes; each
   question keeps its own freeze date;
2. keeps a market once if it is in several sets (the earliest freeze date);
3. drops questions the market already saw as settled (price <= 3% or >= 97%):
   they score near zero for everyone and only make the set look easy;
4. keeps one question per family: one race (both parties count as one), or
   one question asked at several thresholds or dates;
5. picks 30 politics questions and 18 from each other topic, then puts a
   third of every topic in dev and the rest in test.

Run: uv run python build_balanced_set.py  (same seed, same set)
"""

import json
import random
import re
from collections import Counter, defaultdict

from compare_versions import DATA_DIR, resolved_markets

SETS = ["2026-09-27", "2026-10-11", "2026-10-25", "2026-11-08", "2026-11-22"]
SEED = 0
PER_TOPIC = {"politics": 30, "world": 18, "economy": 18, "sports": 18, "entertainment": 18, "other": 18}
DEV_SHARE = 1 / 3
SETTLED = 0.03  # market price at or below this, or at or above 1 minus this

STATES = (
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|"
    "Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|"
    "Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|"
    "New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|"
    "Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|"
    "West Virginia|Wisconsin|Wyoming"
)
TOPICS = [  # first match wins
    ("politics", r"House|Senate|[Gg]overnor|[Ee]lection|Democratic|Republican|[Mm]ayor|primary|ballot|"
                 r"Proposition|Amendment|Measure|redistrict|Congress|\bvote|seat|[Bb]lue (wave|tsunami)"),
    ("world", r"Russia|Ukraine|Iran|Israel|Gaza|China|Xi |Putin|North Korea|Hormuz|NATO|blockade|"
              r"ceasefire|war\b|Secretary|Supreme Court|Trump|tariff|Venezuela|Taiwan"),
    ("economy", r"CPI|jobs|unemploy|oil|WTI|S&P|Nasdaq|Bitcoin|BTC|ETH|price|Fed |GDP|inflation|FDV|"
                r"stock|employ|revenue|earnings|customers|market cap|IPO|policies in force|\$"),
    ("entertainment", r"Rotten|Grammy|Oscar|Emmy|box office|[Aa]lbum|film|movie|Billboard|Spotify|"
                      r"song|#1 hit|Netflix|award|perform"),
    ("sports", r"game|season|Championship|Champion\b|Cup|title|Bowl|Series|match|NFL|NBA|MLB|NHL|"
               r"[Ff]ootball|Baseball|NASCAR|Playoff|Worlds|F1|Grand Prix|UFC|tennis|next team|FIDE"),
]


def topic(text: str) -> str:
    for name, pattern in TOPICS:
        if re.search(pattern, text):
            return name
    return "other"


def family(text: str) -> str:
    """Questions with the same family are one event asked in several ways."""
    if topic(text) == "politics":
        district = re.search(r"\b([A-Z]{2})-?(\d{1,2}|AL)\b", text)
        if district:
            return f"race:{district.group(1)}-{district.group(2)}"
        statewide = re.search(
            rf"(Lieutenant Governor|[Gg]overnor|Senate|Attorney General|Secretary of State).*?\b({STATES})\b"
            rf"|\b({STATES})\b.*?(Lieutenant Governor|[Gg]overnor|Senate|Attorney General)",
            text,
        )
        if statewide:
            office = (statewide.group(1) or statewide.group(4)).lower()
            return f"race:{office}:{statewide.group(2) or statewide.group(3)}"
    t = text.lower()
    t = re.sub(r"\[.*?\]", "", t)  # "[Yes: Above 80]"
    t = re.sub(r"\b(democratic|republican|democrat|gop)\b", "PARTY", t)
    t = re.sub(r"\b(january|february|march|april|may|june|july|august|september|october|"
               r"november|december|sep|oct|nov|dec)\b", "MONTH", t)
    t = re.sub(r"\d[\d,.]*", "#", t)  # thresholds and dates
    return re.sub(r"\s+", " ", t).strip(" ?")


def main() -> None:
    markets: dict[str, dict] = {}
    for set_date in SETS:  # oldest first, so a repeated market keeps its earliest freeze date
        for q in resolved_markets(set_date):
            markets.setdefault(q["id"], q)
    candidates = [q for q in markets.values() if SETTLED < q["market_price"] < 1 - SETTLED]

    rng = random.Random(SEED)
    families: dict[str, list[dict]] = defaultdict(list)
    for q in sorted(candidates, key=lambda q: q["id"]):
        families[family(q["question"])].append(q)
    one_per_family = [rng.choice(qs) for _, qs in sorted(families.items())]

    by_topic: dict[str, list[dict]] = defaultdict(list)
    for q in one_per_family:
        by_topic[topic(q["question"])].append(q)

    chosen = []
    for name, count in PER_TOPIC.items():
        qs = by_topic[name][:]
        rng.shuffle(qs)
        picked = qs[:count]
        n_dev = round(len(picked) * DEV_SHARE)
        for i, q in enumerate(picked):
            chosen.append({**q, "topic": name, "split": "dev" if i < n_dev else "test"})
    chosen.sort(key=lambda q: (q["split"], q["topic"], q["id"]))

    out = DATA_DIR / "questions_balanced.json"
    out.write_text(
        json.dumps(
            {
                "source": f"Built by build_balanced_set.py (seed {SEED}) from ForecastBench question sets "
                          f"{', '.join(SETS)} (https://www.forecastbench.org)",
                "license": "CC BY-SA 4.0",
                "questions": chosen,
            },
            indent=1,
        )
    )
    print(f"{len(markets)} resolved markets, {len(candidates)} not already settled, "
          f"{len(families)} families. Saved {len(chosen)} questions to {out}")
    for split in ("dev", "test"):
        qs = [q for q in chosen if q["split"] == split]
        market_brier = sum((q["market_price"] - q["outcome"]) ** 2 for q in qs) / len(qs)
        print(f"  {split}: {len(qs)} questions, {sum(q['outcome'] for q in qs) / len(qs):.0%} resolved yes, "
              f"market Brier {market_brier:.3f}, topics {dict(Counter(q['topic'] for q in qs))}")


if __name__ == "__main__":
    main()
