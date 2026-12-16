"""Milestone 4 (Task 4.1) verification: Backend Worker AST validity & live FastAPI WebSocket execution."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from agents.local_coder import agenerate_backend_code, build_backend_worker_prompt
from agents.orchestrator import BackendContract, EndpointSpec, WebSocketEventSpec


async def test_backend_worker_websocket_generation_and_live_connect(tmp_path: Path) -> None:
    """Generate a FastAPI WebSocket server on `qwen314b-32k:latest`, parse AST, and connect a live client."""
    contract = BackendContract(
        language="python",
        framework="FastAPI",
        target_file="backend/ws_order_server.py",
        endpoints=[
            EndpointSpec(
                method="GET",
                path="/api/health",
                request_schema={},
                response_schema={"status": "str"},
            )
        ],
        websocket_events=[
            WebSocketEventSpec(
                route="/ws/orders",
                event_name="order_update",
                direction="server_to_client",
                payload_schema={"order_id": "str", "price": "float"},
            )
        ],
        require_heartbeat=True,
        require_reconnect_safety=True,
    )

    # Verify stack-agnostic prompt builder also supports non-FastAPI stacks (e.g., Spring Boot)
    spring_contract = BackendContract(
        language="java",
        framework="Spring Boot",
        target_file="OrderController.java",
        endpoints=[EndpointSpec(method="GET", path="/api/orders")],
    )
    sys_p, usr_p = build_backend_worker_prompt(spring_contract)
    assert "Spring Boot" in sys_p and "OrderController.java" in usr_p

    # Live generation on Apple Metal GPU via `qwen314b-32k:latest`
    generated_code = await agenerate_backend_code(contract)
    assert len(generated_code.strip()) > 50

    # 1. Must parse cleanly with Python AST
    ast.parse(generated_code)

    # 2. Dynamically load generated FastAPI module and connect a live WebSocket + HTTP test client
    mod_file = tmp_path / "ws_order_server.py"
    mod_file.write_text(generated_code, encoding="utf-8")

    spec = importlib.util.spec_from_file_location("generated_ws_order_server", mod_file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["generated_ws_order_server"] = module
    spec.loader.exec_module(module)

    assert hasattr(module, "app"), "Generated FastAPI module must expose top-level `app`"

    with TestClient(module.app) as client:
        with client.websocket_connect("/ws/orders") as ws:
            ws.send_text("ping")
            first_msg = ws.receive_text()
            assert first_msg, "Expected non-empty WebSocket response/event from generated server"
