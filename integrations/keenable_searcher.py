import asyncio
import json
import os
from typing import Any
from urllib.request import Request, urlopen

PUBLIC_SEARCH_URL = "https://api.keenable.ai/v1/search/public"
KEYED_SEARCH_URL = "https://api.keenable.ai/v1/search"
APP_TITLE = "metac-bot-template"


class KeenableSearcher:
    """Keyless web search via Keenable. Optional KEENABLE_API_KEY raises limits."""

    def __init__(
        self,
        api_key: str | None = None,
        max_results: int = 10,
        timeout_seconds: int = 30,
    ) -> None:
        self.api_key = (api_key or os.getenv("KEENABLE_API_KEY") or "").strip() or None
        self.max_results = max(1, min(max_results, 50))
        self.timeout_seconds = timeout_seconds

    async def invoke(self, query: str) -> str:
        return await asyncio.to_thread(self.get_formatted_results, query)

    def get_formatted_results(self, query: str) -> str:
        results = self._search(query)
        if not results:
            return "No Keenable search results found."
        lines = []
        for rank, item in enumerate(results, start=1):
            title = item.get("title") or item.get("url") or "Untitled"
            url = item.get("url") or ""
            snippet = item.get("description") or item.get("snippet") or ""
            lines.append(f"{rank}. {title}\n   {url}\n   {snippet}".rstrip())
        return "\n\n".join(lines)

    def _search(self, query: str) -> list[dict[str, Any]]:
        url = KEYED_SEARCH_URL if self.api_key else PUBLIC_SEARCH_URL
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Keenable-Title": APP_TITLE,
        }
        payload = json.dumps(
            {"query": query, "max_results": self.max_results}
        ).encode("utf-8")
        request = Request(url, data=payload, headers=headers, method="POST")
        if self.api_key:
            request.add_unredirected_header("X-API-Key", self.api_key)
        with urlopen(request, timeout=self.timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        return [item for item in (body.get("results") or []) if item.get("url")]
