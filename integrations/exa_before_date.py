"""News search with Exa, limited to pages published before a given date.

Why not forecasting_tools' ExaSearcher: it asks Exa to re-crawl every page
live, so a page published before the cutoff but edited later would show the
later edits. Here we ask for Exa's stored copy instead, drop results with no
publish date, and check the date again ourselves.
"""

import asyncio
import logging
import os
import re
from datetime import datetime, timedelta

import aiohttp

logger = logging.getLogger(__name__)

EXA_SEARCH_URL = "https://api.exa.ai/search"

# Prediction markets and forecasting sites: their pages show the resolution
# once a question resolves, whatever date Exa has on file for them.
EXCLUDED_DOMAINS = [
    "polymarket.com",
    "kalshi.com",
    "metaculus.com",
    "manifold.markets",
    "predictit.org",
    "goodjudgment.io",
]


# A date like "November 19, 2026", "Nov. 19 2026", "19 November 2026" or "2026-11-19".
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
_DATE = re.compile(
    rf"(?P<mdy>{_MONTH}\s+\d{{1,2}},?\s+\d{{4}})"
    rf"|(?P<dmy>\d{{1,2}}\s+{_MONTH}\s+\d{{4}})"
    r"|(?P<iso>\d{4}-\d{2}-\d{2})"
)
# Words that mark a later date as news from after the cutoff, not a deadline.
_LEAK_WORD = re.compile(r"(updat|publish|posted|modif|resolved|settled|as of)", re.I)
_CLOCK_AFTER = re.compile(r"[,\s]*(at\s+)?\d{1,2}:\d{2}")
_CLOCK_BEFORE = re.compile(r"\d{1,2}:\d{2}(:\d{2})?\s*$")
# A deadline: "on November 3, 2026", "by Nov. 30, 2026", "the November 3, 2026 ballot".
_DEADLINE = re.compile(r"\b(on|by|before|until|till|through|after|from|the)\s+$", re.I)


def _parse(match: re.Match) -> datetime | None:
    text = re.sub(r"[.,]", "", match.group(0))
    for fmt in ("%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text.replace("Sept ", "Sep "), fmt)
        except ValueError:
            pass
    return None


def late_date_stamp(text: str, cutoff: datetime) -> str | None:
    """A date on or after the cutoff that looks like news from after the
    cutoff, if the text has one.

    Articles written before the cutoff mention later dates as deadlines
    ("the election on November 3, 2026", "release by Nov. 30, 2026"), so a
    later date right after on/by/before/until/through/after/from/the is
    allowed. Any other later date counts: bylines ("By Jane Doe Nov 18,
    2026", "Thursday, October 22, 2026"), "updated/resolved/as of" stamps,
    dates next to a clock time, lists of related articles."""
    for m in _DATE.finditer(text):
        date = _parse(m)
        if date is None or date < cutoff:
            continue
        before = text[max(0, m.start() - 40) : m.start()]
        if (
            _LEAK_WORD.search(before)
            or _CLOCK_AFTER.match(text, m.end())
            or _CLOCK_BEFORE.search(before)
            or not _DEADLINE.search(before)
        ):
            return m.group(0)
    return None


async def fetch_before(
    query: str,
    before_date: str,
    num_results: int = 15,
    category: str | None = "news",
) -> tuple[list[dict], list[tuple[str, str]]]:
    """Exa results published before `before_date` (YYYY-MM-DD).
    Returns (kept results, [(url, why dropped)])."""
    cutoff = datetime.strptime(before_date, "%Y-%m-%d")
    payload = {
        "query": query,
        "type": "auto",
        "numResults": num_results,
        # within the year before the cutoff: also skips pages Exa misdates
        # years back (seen: November 2026 articles dated 2019)
        "startPublishedDate": (cutoff - timedelta(days=365)).isoformat() + "Z",
        # the day before the cutoff, end of day: nothing from the cutoff day itself
        "endPublishedDate": (cutoff - timedelta(milliseconds=1)).isoformat() + "Z",
        "excludeDomains": EXCLUDED_DOMAINS,
        "contents": {
            "highlights": {"query": query, "numSentences": 4, "highlightsPerUrl": 3},
            # the top of the page, where bylines and "updated" stamps are
            "text": {"maxCharacters": 3000},
            "livecrawl": "never",
        },
    }
    if category:
        payload["category"] = category
    headers = {"x-api-key": os.environ["EXA_API_KEY"], "content-type": "application/json"}
    async with aiohttp.ClientSession() as session:
        async with session.post(EXA_SEARCH_URL, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            data = await resp.json()

    kept, dropped = [], []
    for r in data.get("results", []):
        url = r.get("url") or ""
        published = r.get("publishedDate")
        if not published:
            dropped.append((url, "no publish date"))  # can't tell if it leaks
            continue
        if datetime.fromisoformat(published.rstrip("Z")) >= cutoff:
            dropped.append((url, f"published {published[:10]}"))
            continue
        stamp = late_date_stamp((r.get("text") or "") + "\n" + "\n".join(r.get("highlights", [])), cutoff)
        if stamp:
            dropped.append((url, f"dated {stamp} on the page"))
            continue
        kept.append(r)
    return kept, dropped


def _format(
    kept: list[dict],
    before_date: str,
    max_chars_per_page: int | None = None,
    max_total_chars: int | None = None,
) -> str:
    """The pages as text for the forecaster, one block per page.
    Optional character caps keep giant articles (e.g. Substack lists) from
    flooding the prompt while preserving the newest pages first."""
    blocks = []
    total_chars = 0
    for r in kept:
        highlights = "\n".join(f"   - {h.strip()}" for h in r.get("highlights", []))
        if max_chars_per_page is not None and len(highlights) > max_chars_per_page:
            highlights = highlights[:max_chars_per_page].rstrip() + "..."
        block = (
            f"[{r['publishedDate'][:10]}] {r.get('title') or 'Untitled'}\n"
            f"   {r.get('url')}\n{highlights}"
        )
        if max_total_chars is not None and blocks and total_chars + len(block) > max_total_chars:
            break
        blocks.append(block)
        total_chars += len(block)
    if not blocks:
        return f"No search results published before {before_date}."
    return f"Search results published before {before_date}:\n\n" + "\n\n".join(blocks)


async def search_before(query: str, before_date: str, num_results: int = 15) -> str:
    """Search Exa for `query`, keeping only pages published before `before_date`
    (YYYY-MM-DD). Returns the results as text, one block per page."""
    kept, dropped = await fetch_before(query, before_date, num_results)
    # Dropped pages are logged, not shown to the forecaster: their URLs can
    # give the answer away ("...-defeats-...-to-win-reelection").
    logger.info(f"Exa: kept {len(kept)}, dropped {len(dropped)}: {dropped}")
    return _format(kept, before_date)


async def fetch_before_many(
    queries: list[str],
    before_date: str,
    num_results: int = 8,
    category: str | None = "news",
) -> list[dict]:
    """One Exa search per query, with the same date checks as search_before.
    Returns deduplicated kept page dicts, newest first."""
    results = await asyncio.gather(
        *(fetch_before(q, before_date, num_results, category=category) for q in queries)
    )
    pages: dict[str, dict] = {}
    for kept, dropped in results:
        logger.info(f"Exa: kept {len(kept)}, dropped {len(dropped)}: {dropped}")
        for r in kept:
            pages.setdefault(r.get("url"), r)
    return sorted(pages.values(), key=lambda r: r["publishedDate"], reverse=True)


def format_pages(
    pages: list[dict],
    before_date: str,
    max_chars_per_page: int | None = None,
    max_total_chars: int | None = None,
) -> str:
    """Format deduplicated Exa pages (newest first) into text for the forecaster."""
    deduped: dict[str, dict] = {}
    for r in pages:
        deduped.setdefault(r.get("url"), r)
    merged = sorted(deduped.values(), key=lambda r: r["publishedDate"], reverse=True)
    return _format(
        merged,
        before_date,
        max_chars_per_page=max_chars_per_page,
        max_total_chars=max_total_chars,
    )


async def search_before_many(
    queries: list[str],
    before_date: str,
    num_results: int = 8,
    max_chars_per_page: int | None = None,
    max_total_chars: int | None = None,
    category: str | None = "news",
) -> str:
    """One Exa search per query, with the same date checks as search_before.
    The pages are merged without duplicates, newest first."""
    merged = await fetch_before_many(queries, before_date, num_results, category=category)
    return _format(
        merged,
        before_date,
        max_chars_per_page=max_chars_per_page,
        max_total_chars=max_total_chars,
    )
