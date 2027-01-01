"""Deterministic offline tests for tool_use.stop_reason_router."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tool_use.stop_reason_router import (
    LoopConfig,
    execute_tool_batch,
    has_truncated_tool_use,
    run_resilient_tool_loop,
)


@dataclass
class FakeMessage:
    stop_reason: str
    content: list[dict[str, Any]]
    stop_details: dict[str, Any] | None = None


class ScriptedMessagesClient:
    """Mock Anthropic client replaying scripted Messages API responses and recording calls."""

    def __init__(self, responses: list[FakeMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    def create(self, **kwargs: Any) -> FakeMessage:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("Unexpected extra client.messages.create call")
        return self._responses.pop(0)


TOOLS = [
    {
        "name": "lookup_order",
        "description": "Fetch an order by numeric ID.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    }
]


def test_mixed_tool_batch_pairs_every_tool_use_id() -> None:
    blocks = [
        {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "lookup_order",
            "input": {"order_id": "1042"},
        },
        {"type": "tool_use", "id": "toolu_2", "name": "lookup_order", "input": {"order_id": ""}},
        {"type": "tool_use", "id": "toolu_3", "name": "missing_tool", "input": {}},
    ]
    results, dispatched, errors = execute_tool_batch(
        blocks,
        handlers={"lookup_order": lambda args: f"order:{args['order_id']}:shipped"},
        validators={
            "lookup_order": lambda args: None if args.get("order_id") else "order_id is required"
        },
    )
    assert dispatched == 1
    assert errors == 2
    assert [r["tool_use_id"] for r in results] == ["toolu_1", "toolu_2", "toolu_3"]
    assert results[0].get("is_error") is None
    assert results[1]["is_error"] is True
    assert results[2]["is_error"] is True


def test_pause_turn_and_max_tokens_truncated_tool_use_recover_cleanly() -> None:
    side_effects: list[str] = []
    client = ScriptedMessagesClient(
        [
            FakeMessage(
                stop_reason="pause_turn",
                content=[{"type": "text", "text": "Server step 1 paused cleanly."}],
            ),
            FakeMessage(
                stop_reason="max_tokens",
                content=[
                    {
                        "type": "tool_use",
                        "id": "toolu_cut",
                        "name": "lookup_order",
                        "partial_json": '{"order_id": "10',
                    }
                ],
            ),
            FakeMessage(
                stop_reason="tool_use",
                content=[
                    {
                        "type": "tool_use",
                        "id": "toolu_ok",
                        "name": "lookup_order",
                        "input": {"order_id": "1042"},
                    }
                ],
            ),
            FakeMessage(
                stop_reason="end_turn",
                content=[{"type": "text", "text": "Order 1042 is shipped."}],
            ),
        ]
    )

    def handle_lookup(args: dict[str, Any]) -> str:
        side_effects.append(args["order_id"])
        return "shipped"

    res = run_resilient_tool_loop(
        client,
        user_prompt="Check order 1042",
        tools=TOOLS,
        handlers={"lookup_order": handle_lookup},
        config=LoopConfig(initial_max_tokens=512, max_tokens_ceiling=2048),
    )

    assert res.status == "completed"
    assert res.text == "Order 1042 is shipped."
    assert res.pause_continuations == 1
    assert res.truncation_retries == 1
    assert side_effects == ["1042"]  # truncated call was never dispatched
    assert client.calls[2]["max_tokens"] == 1024
    # Truncated tool_use block must NOT remain in the retried conversation messages
    sent_blocks = [
        b
        for msg in client.calls[2]["messages"]
        if isinstance(msg.get("content"), list)
        for b in msg["content"]
    ]
    assert not any(isinstance(b, dict) and b.get("id") == "toolu_cut" for b in sent_blocks)


def test_context_window_exceeded_compacts_prior_tool_results() -> None:
    client = ScriptedMessagesClient(
        [
            FakeMessage(
                stop_reason="tool_use",
                content=[
                    {
                        "type": "tool_use",
                        "id": "toolu_big",
                        "name": "lookup_order",
                        "input": {"order_id": "999"},
                    }
                ],
            ),
            FakeMessage(stop_reason="model_context_window_exceeded", content=[]),
            FakeMessage(
                stop_reason="end_turn",
                content=[{"type": "text", "text": "Recovered after compaction."}],
            ),
        ]
    )

    res = run_resilient_tool_loop(
        client,
        user_prompt="Inspect big order",
        tools=TOOLS,
        handlers={"lookup_order": lambda _: "X" * 1000},
        config=LoopConfig(max_tool_output_chars=80),
    )

    assert res.status == "completed"
    assert res.compactions == 1
    retried_user_content = client.calls[2]["messages"][-1]["content"]
    assert retried_user_content[0]["content"].endswith("...[compacted]")


def test_refusal_halts_without_resubmitting() -> None:
    client = ScriptedMessagesClient(
        [
            FakeMessage(
                stop_reason="refusal",
                content=[],
                stop_details={"category": "cyber", "explanation": "Blocked by policy"},
            )
        ]
    )
    res = run_resilient_tool_loop(
        client,
        user_prompt="Sensitive prompt",
        tools=TOOLS,
        handlers={},
    )
    assert res.status == "refused"
    assert res.stop_reason == "refusal"
    assert res.stop_details == {"category": "cyber", "explanation": "Blocked by policy"}
    assert len(client.calls) == 1


def test_has_truncated_tool_use_detects_missing_dict_or_partial_json() -> None:
    assert has_truncated_tool_use([{"type": "tool_use", "partial_json": "{bad"}]) is True
    assert has_truncated_tool_use([{"type": "tool_use", "input": None}]) is True
    assert has_truncated_tool_use([{"type": "tool_use", "input": {"ok": 1}}]) is False
