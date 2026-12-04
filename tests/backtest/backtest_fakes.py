from __future__ import annotations

import json
from typing import Any

import httpx


class FakeBatchServer:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.batches: dict[str, dict[str, Any]] = {}
        self.rate_limit = False
        self.fail_get = False
        self.fail_submit = False
        self.failed_batch = False
        self.item_cost = False
        self.bad_items = False
        self.polls: dict[str, int] = {}
        self.not_found_lookups = 0
        self.transient_lookups = 0
        self.byok = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.rate_limit:
            self.rate_limit = False
            return httpx.Response(429)
        if request.method == "POST":
            if self.fail_submit:
                raise httpx.ReadError("submission outcome unknown")
            payload = json.loads(request.content)
            assert list(payload) == ["endpoint", "model", "provider", "completion_window", "requests"]
            batch_id = str(len(self.batches))
            self.batches[batch_id] = payload
            return httpx.Response(202, json={"id": batch_id, "status": "validating"})
        batch_id = request.url.path.split("/")[-2 if request.url.path.endswith("/results") else -1]
        if self.transient_lookups:
            self.transient_lookups -= 1
            raise httpx.ConnectTimeout("simulated network blip")
        if self.fail_get:
            raise httpx.ReadError("simulated interruption")
        payload = self.batches[batch_id]
        if request.url.path.endswith("/results"):
            rows = [
                {
                    "custom_id": item["custom_id"],
                    "error": None,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "id": item["custom_id"],
                            "choices": [{"message": {"content": item["body"]["session_id"]}}],
                            "usage": {
                                "prompt_tokens": (payload["requests"].index(item) + 1) * 10,
                                "completion_tokens": 5,
                            },
                        },
                    },
                }
                for item in reversed(payload["requests"])
            ]
            if self.item_cost:
                for row in rows:
                    row["response"]["body"]["usage"].update(self.usage_charging(0.02 / len(rows)))
            if self.bad_items:
                rows[0]["error"], rows[0]["response"] = {"message": "item failed"}, None
                rows[1]["response"]["body"]["choices"][0]["message"]["content"] = ""
            offset = int(request.url.params.get("cursor", "0"))
            return httpx.Response(
                200,
                json={
                    "data": rows[offset : offset + 1],
                    "has_more": offset + 1 < len(rows),
                    "next_cursor": str(offset + 1),
                },
            )
        if self.not_found_lookups:
            self.not_found_lookups -= 1
            return httpx.Response(404, json={"error": {"code": 404, "message": f"Batch job {batch_id} not found."}})
        if self.failed_batch:
            return httpx.Response(
                200, json={"id": batch_id, "status": "failed", "error": {"message": "failed upstream"}}
            )
        self.polls[batch_id] = self.polls.get(batch_id, 0) + 1
        if self.polls[batch_id] <= 2:
            return httpx.Response(
                200, json={"id": batch_id, "status": ("validating", "in_progress")[self.polls[batch_id] - 1]}
            )
        return httpx.Response(
            200,
            json={
                "id": batch_id,
                "status": "completed",
                "created_at": 1,
                "finalized_at": 2,
                "usage": self.usage_charging(0.02),
            },
        )

    def usage_charging(self, charge: float) -> dict[str, Any]:
        if self.byok:
            return {"cost": 0, "is_byok": True, "cost_details": {"upstream_inference_cost": charge}}
        return {"cost": charge}
