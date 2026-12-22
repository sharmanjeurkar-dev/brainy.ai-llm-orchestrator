"""Antigravity MCP Bridge: slices Gemini contracts/tasks across all domains and returns a ReviewPacket."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections import deque
from collections.abc import Callable
from typing import Any

from agents.orchestrator import (
    DomainCategory,
    build_review_packet,
    classify_intent,
    decompose_contract_into_chunks,
    extract_interface_summary,
    parse_and_validate_contract,
    slice_prompt_into_rolling_chunks,
)
from agents.vision_agent import (
    async_handoff_gpu_model,
    async_unload_model,
    normalize_visual_gate_output,
    should_open_vision_gate,
)
from gateway.router import extract_workspace_files, resolve_worker_model
from gateway.schemas import (
    ChatCompletionRequest,
    ChatMessage,
    OrchestratorConfig,
    WorkspaceFileUpdate,
    load_orchestrator_config,
)
from gateway.server import OllamaWorkerBackend, WorkerBackend

logger = logging.getLogger(__name__)
MCP_PROTOCOL_VERSION = "2024-11-05"

UNIVERSAL_ORCHESTRATOR_TOOL_SCHEMA: dict[str, Any] = {
    "name": "universal_orchestrator",
    "description": (
        "Execute an Antigravity Gemini contract or scoped task on local Apple Silicon GPU workers "
        "(qwen314b-32k:latest for all coding stacks, qwen3-vl:8b for vision). "
        "Gemini in Antigravity owns all classification, contract design, and post-execution review."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "Scoped task instruction authored by the Antigravity Gemini architect.",
            },
            "domain": {
                "type": "string",
                "enum": ["BACKEND", "ML", "UI", "VISION", "GENERAL_CODE", "SYSTEM_DESIGN", "HYBRID"],
                "description": "Domain classified by the calling Gemini model in Antigravity.",
            },
            "contract_json": {
                "type": "string",
                "description": "Optional SystemContract JSON sliced into context-safe worker chunks.",
            },
            "target_files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional target workspace file paths to populate.",
            },
            "images": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional base64-encoded screenshots or UI mockups for qwen3-vl:8b.",
            },
        },
        "required": ["prompt", "domain"],
    },
}


async def universal_orchestrator(
    prompt: str,
    domain: str | None = None,
    target_files: list[str] | None = None,
    images: list[str] | None = None,
    contract_json: str | None = None,
    *,
    antigravity_host: Callable[[str], str | dict[str, Any]] | None = None,
    config: OrchestratorConfig | None = None,
    backend: WorkerBackend | None = None,
) -> dict[str, Any]:
    """Slice Antigravity contracts/prompts into 4K-safe tasks, execute on M5 GPU, and return a ReviewPacket."""
    if not prompt or not prompt.strip():
        raise ValueError("universal_orchestrator requires a non-empty 'prompt'.")

    resolved_config = config or load_orchestrator_config()
    resolved_backend: WorkerBackend = backend or OllamaWorkerBackend(resolved_config)

    validated_contract = (
        parse_and_validate_contract(contract_json) if contract_json else None
    )

    # 100% Antigravity-driven routing: uses Antigravity's explicit domain or SystemContract
    explicit_decision = (
        domain if (domain and domain.strip().lower() != "auto") else None
    )
    routing = classify_intent(
        prompt,
        contract=validated_contract,
        antigravity_decision=explicit_decision,
        antigravity_host=antigravity_host,
        config=resolved_config,
    )
    effective_domain: DomainCategory = routing.domain

    # Issue #11: SYSTEM_DESIGN is owned exclusively by the Antigravity Architect — never execute on local workers
    if effective_domain == "SYSTEM_DESIGN" and validated_contract is None:
        return {
            "status": "architect_owned",
            "origin_id": "antigravity",
            "domain": "SYSTEM_DESIGN",
            "worker_model": routing.worker_model,
            "contract_validated": False,
            "tasks_executed": 0,
            "content": (
                "SYSTEM_DESIGN is owned exclusively by the Antigravity Architect. "
                "Author a validated SystemContract before dispatching implementation chunks to local workers."
            ),
            "target_files": [],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    # Path A: Multi-chunk Contract Execution — Gate First, Pure Coder Queue Second
    if validated_contract is not None:
        # 1. Queue ONLY pure coder chunks upfront so pending code work is safely buffered without Vision mixed in
        coder_chunks = decompose_contract_into_chunks(
            validated_contract,
            has_images=False,
            config=resolved_config,
        )
        pending_coder_queue = deque(coder_chunks)

        chunk_outputs: list[dict[str, Any]] = []
        collected_files: list[WorkspaceFileUpdate] = []
        rolling_interfaces: list[str] = []
        extracted_visual_json: str | None = None
        total_prompt_tokens = 0
        total_completion_tokens = 0
        is_live_ollama = isinstance(resolved_backend, OllamaWorkerBackend)

        # 2. Conditional Vision Gate runs ONCE *before* draining the coder queue (0 ms overhead when closed!)
        # Preserve an explicit VISION / UI_AUDIT / UI request even when a contract only contains backend/ml tracks.
        gate_domain = (
            explicit_decision
            if explicit_decision and explicit_decision.strip().upper() in {"VISION", "UI_AUDIT", "UI"}
            else effective_domain
        )
        vision_gate_open = should_open_vision_gate(
            has_images=bool(images),
            ui_contract=validated_contract.ui_contract,
            domain=gate_domain,
        )
        if vision_gate_open:
            vision_worker_cfg = resolved_config.workers.vision
            if is_live_ollama:
                await async_handoff_gpu_model(vision_worker_cfg.model_id, resolved_config)

            vision_prompt = (
                f"ARCHITECTURE CONTEXT: {validated_contract.system_architecture.overview}\n"
                "Extract structured UI layout, colors, spacing, and component hierarchy JSON from the attached image."
            )
            vision_req = ChatCompletionRequest(
                model=vision_worker_cfg.model_id,
                messages=[ChatMessage(role="user", content=vision_prompt, images=images)],
                max_tokens=1024,
                target_files=["vision_spec.json"],
            )
            vision_had_error = False
            try:
                vision_res = await resolved_backend.chat(vision_worker_cfg, vision_req)
                total_prompt_tokens += vision_res.prompt_tokens
                total_completion_tokens += vision_res.completion_tokens
                extracted_visual_json = normalize_visual_gate_output(vision_res.content)
            except BaseException:
                vision_had_error = True
                raise
            finally:
                # Always release Vision VRAM + wait settle interval BEFORE coder queue starts.
                # Preserve the original extraction error if cleanup also fails, but propagate
                # unload failures when extraction succeeded so the coder queue never overlaps VRAM.
                if is_live_ollama:
                    if vision_had_error:
                        try:
                            await async_unload_model(vision_worker_cfg.model_id, resolved_config)
                        except Exception:  # noqa: BLE001
                            logger.warning(
                                "Best-effort unload of '%s' failed during Vision Gate cleanup",
                                vision_worker_cfg.model_id,
                                exc_info=True,
                            )
                    else:
                        await async_unload_model(vision_worker_cfg.model_id, resolved_config)

            chunk_outputs.append(
                {
                    "chunk_id": "gate_00_vision",
                    "domain": "VISION",
                    "worker_model": vision_worker_cfg.model_id,
                    "target_file": "vision_spec.json",
                    "allocated_context_window": vision_worker_cfg.default_context,
                    "content": vision_res.content,
                }
            )
        elif is_live_ollama and pending_coder_queue:
            # Ensure no leftover vision model is occupying VRAM before starting the coder run
            await async_handoff_gpu_model(resolved_config.workers.coder.model_id, resolved_config)

        # 3. Drain pure coder queue straight through on warm `qwen314b-32k:latest` (`keep_alive: "6m"`)
        while pending_coder_queue:
            chunk = pending_coder_queue.popleft()

            prompt_with_continuity = chunk.scoped_prompt
            if chunk.domain == "UI" and extracted_visual_json:
                prompt_with_continuity = (
                    f"{chunk.scoped_prompt}\n\n"
                    f"EXTRACTED VISUAL SPEC FROM VISION GATE:\n{extracted_visual_json}"
                )
                if rolling_interfaces:
                    prior_summary = "\n".join(rolling_interfaces[-2:])
                    prompt_with_continuity = (
                        f"PRIOR COMPLETED CHUNK INTERFACES (for continuity only):\n{prior_summary}\n\n"
                        f"{prompt_with_continuity}"
                    )
            elif rolling_interfaces:
                prior_summary = "\n".join(rolling_interfaces[-2:])
                prompt_with_continuity = (
                    f"PRIOR COMPLETED CHUNK INTERFACES (for continuity only):\n{prior_summary}\n\n"
                    f"{chunk.scoped_prompt}"
                )

            chat_req = ChatCompletionRequest(
                model=chunk.worker_model,
                messages=[ChatMessage(role="user", content=prompt_with_continuity)],
                max_tokens=chunk.max_output_tokens,
                target_files=[chunk.target_file],
            )
            worker = resolve_worker_model(chat_req, resolved_config, domain=chunk.domain)
            result = await resolved_backend.chat(worker, chat_req)

            total_prompt_tokens += result.prompt_tokens
            total_completion_tokens += result.completion_tokens
            rolling_interfaces.append(
                f"[{chunk.target_file}]: {extract_interface_summary(result.content)}"
            )

            updates = extract_workspace_files(
                assistant_text=result.content,
                prompt_text=chunk.scoped_prompt,
                explicit_targets=[chunk.target_file],
            )
            collected_files.extend(updates)
            chunk_outputs.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "domain": chunk.domain,
                    "worker_model": worker.model_id,
                    "target_file": chunk.target_file,
                    "allocated_context_window": chunk.allocated_context_window,
                    "content": result.content,
                }
            )

        review_packet = build_review_packet(validated_contract, chunk_outputs)
        return {
            "status": "awaiting_architect_review",
            "origin_id": "antigravity",
            "domain": effective_domain,
            "worker_model": chunk_outputs[-1]["worker_model"] if chunk_outputs else resolved_config.workers.coder.model_id,
            "contract_validated": True,
            "chunks": chunk_outputs,
            "review_packet": review_packet.model_dump(),
            "content": "\n\n".join(c["content"] for c in chunk_outputs),
            "target_files": [u.model_dump() for u in collected_files],
            "usage": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
            },
        }

    # Path B: All-domain continuous rolling prompt execution (works for BACKEND, ML, UI, VISION, HYBRID, GENERAL_CODE)
    rolling_tasks = slice_prompt_into_rolling_chunks(
        prompt,
        domain=effective_domain,
        target_file=(target_files[0] if target_files else "output.txt"),
        config=resolved_config,
    )

    collected_content: list[str] = []
    collected_updates: list[WorkspaceFileUpdate] = []
    rolling_summaries: list[str] = []
    prompt_tok_sum = 0
    comp_tok_sum = 0
    last_worker_id = resolved_config.workers.coder.model_id

    for task_chunk in rolling_tasks:
        task_prompt = task_chunk.scoped_prompt
        if rolling_summaries and task_chunk.domain != "VISION":
            task_prompt = (
                "PRIOR TASK INTERFACE SUMMARY:\n"
                + "\n".join(rolling_summaries[-2:])
                + "\n\n"
                + task_prompt
            )
        chat_req = ChatCompletionRequest(
            model=task_chunk.worker_model,
            messages=[
                ChatMessage(
                    role="user",
                    content=task_prompt,
                    images=(images if task_chunk.order == 1 else None),
                )
            ],
            max_tokens=task_chunk.max_output_tokens,
            target_files=target_files,
        )
        worker = resolve_worker_model(chat_req, resolved_config, domain=effective_domain)
        last_worker_id = worker.model_id
        result = await resolved_backend.chat(worker, chat_req)

        prompt_tok_sum += result.prompt_tokens
        comp_tok_sum += result.completion_tokens
        collected_content.append(result.content)
        rolling_summaries.append(extract_interface_summary(result.content))
        collected_updates.extend(
            extract_workspace_files(
                assistant_text=result.content,
                prompt_text=prompt,
                explicit_targets=target_files,
            )
        )

    return {
        "status": "completed",
        "origin_id": "antigravity",
        "domain": effective_domain,
        "worker_model": last_worker_id,
        "contract_validated": False,
        "tasks_executed": len(rolling_tasks),
        "content": "\n\n".join(collected_content),
        "target_files": [u.model_dump() for u in collected_updates],
        "usage": {
            "prompt_tokens": prompt_tok_sum,
            "completion_tokens": comp_tok_sum,
            "total_tokens": prompt_tok_sum + comp_tok_sum,
        },
    }


class MCPBridgeServer:
    """JSON-RPC 2.0 MCP server enabling Antigravity to discover and invoke `universal_orchestrator`."""

    def __init__(
        self,
        config: OrchestratorConfig | None = None,
        backend: WorkerBackend | None = None,
    ) -> None:
        self._config = config or load_orchestrator_config()
        self._backend: WorkerBackend = backend or OllamaWorkerBackend(self._config)

    async def handle_rpc(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 MCP request or notification."""
        method = message.get("method", "")
        msg_id = message.get("id")
        params = message.get("params") or {}

        if msg_id is None:
            return None

        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": "universal-ai-orchestrator-mcp",
                            "version": "0.3.1",
                        },
                    },
                }

            if method == "ping":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"tools": [UNIVERSAL_ORCHESTRATOR_TOOL_SCHEMA]},
                }

            if method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments") or {}
                if tool_name != "universal_orchestrator":
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "error": {"code": -32602, "message": f"Unknown MCP tool: '{tool_name}'"},
                    }

                payload = await universal_orchestrator(
                    prompt=str(arguments.get("prompt", "")),
                    domain=arguments.get("domain"),
                    target_files=arguments.get("target_files"),
                    images=arguments.get("images"),
                    contract_json=arguments.get("contract_json"),
                    config=self._config,
                    backend=self._backend,
                )
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload)}],
                        "isError": False,
                    },
                }

            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: '{method}'"},
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    async def serve_stdio(self) -> None:
        """Run the MCP JSON-RPC loop over stdin/stdout for Antigravity integration."""
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        await loop.connect_read_pipe(lambda: protocol, sys.stdin)

        while True:
            line = await reader.readline()
            if not line:
                break
            raw = line.decode("utf-8").strip()
            if not raw:
                continue
            request_obj = json.loads(raw)
            response_obj = await self.handle_rpc(request_obj)
            if response_obj is not None:
                sys.stdout.write(json.dumps(response_obj) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    asyncio.run(MCPBridgeServer().serve_stdio())
