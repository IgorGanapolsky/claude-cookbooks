"""Resilient Messages API tool-loop router covering every non-terminal and failure stop_reason."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LoopConfig:
    """Bounded budgets and model defaults for resilient tool loops."""

    model: str = "claude-haiku-5-5"
    initial_max_tokens: int = 1024
    max_tokens_ceiling: int = 4096
    max_turns: int = 12
    max_pause_continuations: int = 3
    max_truncation_retries: int = 2
    max_compactions: int = 2
    max_tool_output_chars: int = 240


@dataclass
class LoopResult:
    """Structured outcome returned when a Messages API loop finishes or halts."""

    status: str
    stop_reason: str
    text: str
    turns_used: int
    pause_continuations: int = 0
    truncation_retries: int = 0
    compactions: int = 0
    tool_calls_dispatched: int = 0
    tool_errors_returned: int = 0
    stop_details: dict[str, Any] | None = None
    trace: list[str] = field(default_factory=list)


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def extract_text(blocks: list[Any]) -> str:
    """Join all text content blocks from an assistant response."""
    parts = [
        _attr(block, "text", "")
        for block in blocks
        if _attr(block, "type") == "text" and _attr(block, "text")
    ]
    return "\n".join(parts)


def serialize_blocks(blocks: list[Any]) -> list[dict[str, Any]]:
    """Convert SDK objects or dicts into JSON-serializable assistant content dicts."""
    serialized: list[dict[str, Any]] = []
    for block in blocks:
        if isinstance(block, dict):
            serialized.append(dict(block))
            continue
        model_dump = getattr(block, "model_dump", None)
        if callable(model_dump):
            serialized.append(model_dump(exclude_none=True))
            continue
        btype = _attr(block, "type")
        if btype == "text":
            serialized.append({"type": "text", "text": _attr(block, "text", "")})
        elif btype == "tool_use":
            serialized.append(
                {
                    "type": "tool_use",
                    "id": _attr(block, "id"),
                    "name": _attr(block, "name"),
                    "input": _attr(block, "input", {}),
                }
            )
        else:
            item = {"type": btype}
            for key in ("id", "name", "input", "thinking", "signature", "content"):
                val = _attr(block, key)
                if val is not None:
                    item[key] = val
            serialized.append(item)
    return serialized


def has_truncated_tool_use(blocks: list[Any]) -> bool:
    """Detect an incomplete tool_use block created when max_tokens interrupts generation."""
    for block in blocks:
        if _attr(block, "type") != "tool_use":
            continue
        tool_input = _attr(block, "input")
        if _attr(block, "partial_json") is not None or not isinstance(tool_input, dict):
            return True
    return False


def compact_tool_history(messages: list[dict[str, Any]], max_chars: int) -> bool:
    """Trim oversized tool_result strings in place; returns True if anything shrank."""
    changed = False
    for msg in messages:
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            continue
        for block in msg["content"]:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            content = block.get("content")
            if isinstance(content, str) and len(content) > max_chars:
                block["content"] = content[:max_chars] + " ...[compacted]"
                changed = True
    return changed


def execute_tool_batch(
    blocks: list[Any],
    handlers: dict[str, Callable[[dict[str, Any]], str]],
    validators: dict[str, Callable[[dict[str, Any]], str | None]] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Validate and execute every tool_use block, guaranteeing one tool_result per ID."""
    results: list[dict[str, Any]] = []
    dispatched = 0
    errors = 0
    validators = validators or {}

    for block in blocks:
        if _attr(block, "type") != "tool_use":
            continue
        tool_id = _attr(block, "id")
        name = _attr(block, "name")
        tool_input = _attr(block, "input")

        if not isinstance(tool_input, dict):
            errors += 1
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "is_error": True,
                    "content": "Validation error: tool input must be a JSON object.",
                }
            )
            continue

        handler = handlers.get(name)
        if handler is None:
            errors += 1
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "is_error": True,
                    "content": f"Unknown tool: {name}",
                }
            )
            continue

        validator = validators.get(name)
        err = validator(tool_input) if validator else None
        if err:
            errors += 1
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "is_error": True,
                    "content": f"Invalid arguments for {name}: {err}",
                }
            )
            continue

        try:
            dispatched += 1
            output = handler(tool_input)
            results.append({"type": "tool_result", "tool_use_id": tool_id, "content": str(output)})
        except Exception as exc:  # noqa: BLE001 - convert client tool exception into is_error tool_result
            errors += 1
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "is_error": True,
                    "content": f"Tool execution failed ({type(exc).__name__}): {exc}",
                }
            )

    return results, dispatched, errors


def run_resilient_tool_loop(
    client: Any,
    *,
    user_prompt: str,
    tools: list[dict[str, Any]],
    handlers: dict[str, Callable[[dict[str, Any]], str]],
    validators: dict[str, Callable[[dict[str, Any]], str | None]] | None = None,
    system: str = "You are a precise assistant. Use tools when needed.",
    config: LoopConfig | None = None,
) -> LoopResult:
    """Execute a Messages API loop handling every stop_reason safely and deterministically."""
    cfg = config or LoopConfig()
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    max_tokens = cfg.initial_max_tokens

    pauses = 0
    truncations = 0
    compactions = 0
    total_dispatched = 0
    total_errors = 0
    trace: list[str] = []

    for turn in range(1, cfg.max_turns + 1):
        response = client.messages.create(
            model=cfg.model,
            max_tokens=max_tokens,
            system=system,
            tools=tools,
            messages=messages,
        )
        stop_reason = _attr(response, "stop_reason", "")
        blocks = list(_attr(response, "content", []) or [])
        trace.append(f"turn={turn}:stop_reason={stop_reason}:max_tokens={max_tokens}")

        if stop_reason in ("end_turn", "stop_sequence"):
            return LoopResult(
                status="completed",
                stop_reason=stop_reason,
                text=extract_text(blocks),
                turns_used=turn,
                pause_continuations=pauses,
                truncation_retries=truncations,
                compactions=compactions,
                tool_calls_dispatched=total_dispatched,
                tool_errors_returned=total_errors,
                trace=trace,
            )

        if stop_reason == "tool_use":
            assistant_content = serialize_blocks(blocks)
            tool_results, dispatched, errors = execute_tool_batch(
                blocks, handlers, validators=validators
            )
            total_dispatched += dispatched
            total_errors += errors
            messages.append({"role": "assistant", "content": assistant_content})
            messages.append({"role": "user", "content": tool_results})
            continue

        if stop_reason == "pause_turn":
            pauses += 1
            if pauses > cfg.max_pause_continuations:
                return LoopResult(
                    status="budget_exhausted_pause",
                    stop_reason=stop_reason,
                    text=extract_text(blocks),
                    turns_used=turn,
                    pause_continuations=pauses - 1,
                    truncation_retries=truncations,
                    compactions=compactions,
                    tool_calls_dispatched=total_dispatched,
                    tool_errors_returned=total_errors,
                    trace=trace,
                )
            # Replay server-paused assistant blocks unchanged so server tools can resume.
            messages.append({"role": "assistant", "content": serialize_blocks(blocks)})
            continue

        if stop_reason == "max_tokens":
            truncations += 1
            truncated_tool = has_truncated_tool_use(blocks)
            next_max = min(max_tokens * 2, cfg.max_tokens_ceiling)
            if truncations > cfg.max_truncation_retries or next_max <= max_tokens:
                return LoopResult(
                    status="truncated_exhausted",
                    stop_reason=stop_reason,
                    text=extract_text(blocks),
                    turns_used=turn,
                    pause_continuations=pauses,
                    truncation_retries=truncations - 1,
                    compactions=compactions,
                    tool_calls_dispatched=total_dispatched,
                    tool_errors_returned=total_errors,
                    trace=trace,
                )
            if truncated_tool:
                # Never append a truncated tool_use or fake tool_result; drop the incomplete turn
                # and re-request from the prior valid state with a larger max_tokens ceiling.
                trace.append("action=drop_truncated_tool_turn_and_bump_max_tokens")
                max_tokens = next_max
                continue
            # Plain-text max_tokens cutoffs without assistant-prefill support retry cleanly
            # with a larger budget rather than prefilling partial assistant text (400 on 5.5).
            trace.append("action=retry_text_turn_with_higher_max_tokens")
            max_tokens = next_max
            continue

        if stop_reason == "model_context_window_exceeded":
            compactions += 1
            shrank = compact_tool_history(messages, cfg.max_tool_output_chars)
            if compactions > cfg.max_compactions or not shrank:
                return LoopResult(
                    status="context_exhausted",
                    stop_reason=stop_reason,
                    text=extract_text(blocks),
                    turns_used=turn,
                    pause_continuations=pauses,
                    truncation_retries=truncations,
                    compactions=compactions - 1,
                    tool_calls_dispatched=total_dispatched,
                    tool_errors_returned=total_errors,
                    trace=trace,
                )
            trace.append("action=compacted_tool_results")
            continue

        if stop_reason == "refusal":
            details = _attr(response, "stop_details")
            if details is not None and not isinstance(details, dict):
                details = {
                    "category": _attr(details, "category"),
                    "explanation": _attr(details, "explanation"),
                }
            return LoopResult(
                status="refused",
                stop_reason=stop_reason,
                text=extract_text(blocks),
                turns_used=turn,
                pause_continuations=pauses,
                truncation_retries=truncations,
                compactions=compactions,
                tool_calls_dispatched=total_dispatched,
                tool_errors_returned=total_errors,
                stop_details=details,
                trace=trace,
            )

        return LoopResult(
            status="unhandled_stop_reason",
            stop_reason=stop_reason or "unknown",
            text=extract_text(blocks),
            turns_used=turn,
            pause_continuations=pauses,
            truncation_retries=truncations,
            compactions=compactions,
            tool_calls_dispatched=total_dispatched,
            tool_errors_returned=total_errors,
            trace=trace,
        )

    return LoopResult(
        status="max_turns_reached",
        stop_reason="max_turns",
        text="",
        turns_used=cfg.max_turns,
        pause_continuations=pauses,
        truncation_retries=truncations,
        compactions=compactions,
        tool_calls_dispatched=total_dispatched,
        tool_errors_returned=total_errors,
        trace=trace,
    )
