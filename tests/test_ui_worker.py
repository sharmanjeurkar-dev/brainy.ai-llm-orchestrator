"""Milestone 4 (Task 4.3) verification: UI Worker React + TypeScript + Tailwind generation & contract sync."""

from __future__ import annotations

import re

from agents.local_coder import agenerate_ui_component
from agents.orchestrator import BackendContract, UIContract, WebSocketEventSpec


_STRING_OR_COMMENT_RE = re.compile(
    r"(?P<str>'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\"|`(?:\\.|[^`\\])*`)"
    r"|(?P<comment>//[^\n]*|/\*.*?\*/)",
    re.DOTALL,
)


def _verify_tsx_structure(tsx_source: str, component_name: str) -> None:
    """Validate TypeScript + JSX structural integrity, balanced delimiters, and typed props."""
    assert component_name in tsx_source, f"Missing component `{component_name}` in generated TSX"
    assert re.search(rf"\binterface\s+{component_name}Props\b|\btype\s+{component_name}Props\b", tsx_source), (
        f"Expected typed `{component_name}Props` declaration in TSX"
    )
    assert "export " in tsx_source, "Expected module export in TSX component"
    assert re.search(r"<[A-Za-z][^>]*>", tsx_source), "Expected JSX elements in TSX output"

    # Single-pass string-aware scrub: replace quoted literals first so `//` inside URLs (e.g. "ws://...") isn't stripped
    scrubbed = _STRING_OR_COMMENT_RE.sub(lambda m: '""' if m.group("str") else "", tsx_source)
    assert scrubbed.count("{") == scrubbed.count("}"), "Unbalanced curly braces `{}` in generated TSX"
    assert scrubbed.count("(") == scrubbed.count(")"), "Unbalanced parentheses `()` in generated TSX"


def test_verify_tsx_structure_preserves_quoted_websocket_urls() -> None:
    """Issue #9: Verify literal `ws://...` URLs inside strings don't get truncated by comment removal."""
    valid_tsx = """
    import React, { useEffect } from "react";

    export interface OrderStatusBadgeProps {
      symbol: string;
    }

    // Real comment containing an unbalanced paren ( and brace { that must be ignored
    export const OrderStatusBadge: React.FC<OrderStatusBadgeProps> = ({ symbol }) => {
      useEffect(() => {
        /* Block comment with unbalanced ( */
        const ws = new WebSocket("ws://localhost:8000/ws/orders");
        const fallback = 'https://example.com/api/orders';
        return () => ws.close();
      }, []);
      return <span className="px-2 py-1">You're viewing {symbol}</span>;
    };
    // It's fine to have an apostrophe in a trailing comment
    """
    _verify_tsx_structure(valid_tsx, "OrderStatusBadge")


async def test_ui_worker_tsx_generation_and_contract_sync() -> None:
    """Generate a React + TypeScript + Tailwind component (with animation & audio cues) matching BackendContract."""
    backend_contract = BackendContract(
        language="python",
        framework="FastAPI",
        target_file="backend/order_feed.py",
        websocket_events=[
            WebSocketEventSpec(
                route="/ws/orders",
                event_name="order_update",
                direction="server_to_client",
                payload_schema={"order_id": "str", "status": "str", "price": "float"},
            )
        ],
    )
    ui_contract = UIContract(
        language="typescript",
        framework="React + Tailwind CSS",
        target_file="ui/OrderStatusBadge.tsx",
        component_name="OrderStatusBadge",
        props_schema={"wsUrl": "string", "symbol": "string"},
        state_hierarchy=["isConnected", "lastOrder"],
        websocket_urls=["ws://localhost:8000/ws/orders"],
        event_listeners=["order_update"],
        animations=["animate-pulse when order_update arrives"],
        audio_cues={"order_update": "subtle Web Audio chime"},
    )

    tsx_code = await agenerate_ui_component(ui_contract)
    _verify_tsx_structure(tsx_code, ui_contract.component_name)

    # Verify all WebSocket events & routes referenced in UIContract match BackendContract
    be_events = {ev.event_name for ev in backend_contract.websocket_events}
    for expected_event in ui_contract.event_listeners:
        assert expected_event in be_events
        assert expected_event in tsx_code, (
            f"Generated TSX must reference contract WebSocket event '{expected_event}'"
        )
    assert "/ws/orders" in tsx_code or "wsUrl" in tsx_code
