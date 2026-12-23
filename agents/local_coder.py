"""Milestone 4 (Tasks 4.1–4.3): Stack-Agnostic Local Coder Worker (`qwen314b-32k:latest`)."""

from __future__ import annotations

import asyncio
import importlib.util
import re
from typing import Any

import httpx

from agents.orchestrator import (
    BackendContract,
    GeneralCodingContract,
    MLContract,
    UIContract,
)
from agents.vision_agent import VisualSpec, async_handoff_gpu_model
from gateway.schemas import OrchestratorConfig, load_orchestrator_config

_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+(?::[^\n`]*)?)?\s*\n(.*?)```", re.DOTALL)


def strip_code_fences(raw_text: str) -> str:
    """Extract pure source code from markdown fences if present; otherwise return trimmed text."""
    matches = _CODE_FENCE_RE.findall(raw_text)
    if matches:
        longest = max(matches, key=len)
        return longest.strip() + "\n"
    return raw_text.strip() + "\n"


async def _invoke_local_coder(
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 1800,
    config: OrchestratorConfig | None = None,
) -> str:
    """Execute a coding chunk on `qwen314b-32k:latest` with settled VRAM handoff, retry resilience, and warm `6m` hold."""
    resolved_config = config or load_orchestrator_config()
    coder = resolved_config.workers.coder

    # Ensure `qwen3-vl:8b` is fully evicted and settled before loading/running the coder
    await async_handoff_gpu_model(coder.model_id, resolved_config)

    prompt_chars = len(system_prompt) + len(user_prompt)
    needed_tokens = (prompt_chars // 3) + 256 + max_tokens
    num_ctx = coder.default_context
    while num_ctx < needed_tokens and num_ctx < coder.max_context:
        num_ctx = min(num_ctx * 2, coder.max_context)

    payload: dict[str, Any] = {
        "model": coder.model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": coder.think,
        "keep_alive": coder.keep_alive,
        "options": {
            "num_ctx": num_ctx,
            "num_thread": resolved_config.hardware.max_cpu_threads,
            "temperature": coder.temperature,
            "num_predict": max_tokens,
        },
    }

    # Retry resilience guarantees queued chunks are never dropped while Ollama reloads `qwen314b-32k:latest`
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            async with httpx.AsyncClient(
                base_url=resolved_config.hardware.ollama_base_url, timeout=180.0
            ) as client:
                resp = await client.post("/api/chat", json=payload)
                resp.raise_for_status()
                content = str((resp.json().get("message") or {}).get("content", ""))
                return strip_code_fences(content)
        except httpx.HTTPError as exc:
            last_exc = exc
            await asyncio.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Local coder '{coder.model_id}' failed after 3 attempts: {last_exc}") from last_exc


# ---------------------------------------------------------------------------
# Task 4.1: Backend Worker (Any Framework: FastAPI, Django, Spring Boot, etc.)
# ---------------------------------------------------------------------------


def build_backend_worker_prompt(contract: BackendContract) -> tuple[str, str]:
    """Construct system and user prompts injecting `BackendContract` rules."""
    sys_prompt = (
        f"You are an expert {contract.language} ({contract.framework}) backend engineer. "
        "Output ONLY clean, complete, runnable source code with zero prose explanations outside code."
    )
    extra_rules: list[str] = [
        "Implement every HTTP endpoint and WebSocket route/event with exact paths and payload keys from the contract.",
    ]
    if contract.require_heartbeat:
        extra_rules.append(
            "Include ping/pong heartbeat handling (e.g., replying with pong or sending periodic heartbeat messages)."
        )
    if contract.require_reconnect_safety:
        extra_rules.append(
            "Include robust try/except disconnect cleanup and an async client reconnect helper function."
        )
    if contract.framework.lower() == "fastapi":
        extra_rules.extend(
            [
                "Expose `app = FastAPI()` at module top level.",
                "In every `@app.websocket(...)` handler: `await websocket.accept()`, immediately send one initial JSON "
                "message matching the `server_to_client` event (`{\"event\": \"<event_name>\", ...schema default values...}`), "
                "and inside a `try ... except WebSocketDisconnect:` loop handle incoming `'ping'` text/JSON by replying `'pong'` "
                "or echoing valid JSON safely.",
            ]
        )

    rules_block = "\n".join(f"- {r}" for r in extra_rules)
    user_prompt = (
        f"Generate `{contract.target_file}` adhering 100% to this BackendContract:\n"
        f"{contract.model_dump_json(indent=2)}\n\n"
        f"MANDATORY IMPLEMENTATION RULES:\n{rules_block}\n\n"
        f"Return ONLY valid {contract.language} code."
    )
    return sys_prompt, user_prompt


async def agenerate_backend_code(
    contract: BackendContract,
    *,
    config: OrchestratorConfig | None = None,
) -> str:
    """Asynchronously generate backend code adhering strictly to `BackendContract`."""
    sys_p, usr_p = build_backend_worker_prompt(contract)
    return await _invoke_local_coder(sys_p, usr_p, config=config)


def generate_backend_code(
    contract: BackendContract,
    *,
    config: OrchestratorConfig | None = None,
) -> str:
    """Synchronously generate backend code adhering strictly to `BackendContract`."""
    return asyncio.run(agenerate_backend_code(contract, config=config))


# ---------------------------------------------------------------------------
# Task 4.2: Machine Learning Worker (PyTorch, Lightning, TF, XGBoost, etc.)
# ---------------------------------------------------------------------------


def build_ml_worker_prompt(contract: MLContract) -> tuple[str, str]:
    """Construct system and user prompts injecting `MLContract` tensor & loss rules."""
    sys_prompt = (
        f"You are an expert {contract.language} Machine Learning engineer specializing in {contract.framework}. "
        "Output ONLY clean, complete, runnable source code with zero prose outside code."
    )
    fw_lower = contract.framework.lower()
    rules: list[str] = [
        f"Define class `{contract.model_class_name}`.",
        f"Enforce explicit input shape assertion in `forward(self, x)` verifying input matches {list(contract.input_shape)} "
        "(allowing dynamic batch dimension `x.shape[0]` while asserting rank `x.ndim` and feature dimensions `x.shape[1:]`).",
        f"Ensure `forward(self, x)` returns a tensor matching output shape {list(contract.output_shape)} "
        "(matching batch size `x.shape[0]` and remaining dimensions).",
    ]
    if "lightning" in fw_lower or "pytorch" in fw_lower or "torch" in fw_lower:
        base_cls = "L.LightningModule" if "lightning" in fw_lower else "nn.Module"
        rules.extend(
            [
                "Import `torch`, `torch.nn as nn`, and `lightning as L`.",
                f"Subclass `{base_cls}`.",
                f"Use `nn.{contract.loss_criterion}()` (or equivalent PyTorch loss) for `{contract.loss_criterion}`.",
                "CRITICAL AXIS & RNN RULE: NEVER place `nn.LSTM` or `nn.GRU` inside `nn.Sequential` (RNNs return a tuple `(out, hidden)`, breaking `nn.Sequential`!). "
                "Define layers as separate attributes (e.g. `self.encoder = nn.LSTM(..., batch_first=True)` and `self.head = nn.Linear(...)`), "
                "unpack `out, _ = self.encoder(x)` in `forward`, pool over time (`out[:, -1, :]` or `out.mean(dim=1)`), and pass to `self.head(...)`. "
                "If using `nn.Conv1d`, always call `x = x.transpose(1, 2)` first.",
                "Implement `training_step(self, batch, batch_idx)` accepting `(x, y)` tuple (or tensor `batch`), "
                "computing predictions via `self(x)`, and returning a 0-dim scalar loss tensor (`loss.ndim == 0`).",
                "Implement `configure_optimizers(self)` returning `torch.optim.Adam(self.parameters(), lr=1e-3)`.",
            ]
        )

    rules_block = "\n".join(f"- {r}" for r in rules)
    user_prompt = (
        f"Generate `{contract.target_file}` adhering 100% to this MLContract:\n"
        f"{contract.model_dump_json(indent=2)}\n\n"
        f"MANDATORY IMPLEMENTATION RULES:\n{rules_block}\n\n"
        f"Return ONLY valid {contract.language} code."
    )
    return sys_prompt, user_prompt


def _missing_ml_runtime_packages(contract: MLContract) -> list[str]:
    """Return missing optional ML packages required for CPU dry-run validation of a Torch/Lightning contract."""
    if contract.language.lower() != "python":
        return []
    fw_lower = contract.framework.lower()
    required: list[str] = []
    if any(k in fw_lower for k in ("torch", "lightning")):
        required.append("torch")
    if "lightning" in fw_lower:
        required.append("lightning")
    return [pkg for pkg in required if importlib.util.find_spec(pkg) is None]


async def agenerate_ml_component(
    contract: MLContract,
    *,
    validate_runtime: bool = True,
    config: OrchestratorConfig | None = None,
) -> str:
    """Asynchronously generate ML model/pipeline code adhering strictly to `MLContract`."""
    should_validate_torch = (
        validate_runtime
        and contract.language.lower() == "python"
        and any(k in contract.framework.lower() for k in ("torch", "lightning"))
    )
    if should_validate_torch:
        missing = _missing_ml_runtime_packages(contract)
        if missing:
            raise RuntimeError(
                f"Missing optional ML runtime package(s) {missing} required to validate "
                f"'{contract.framework}' contracts. Install them via `pip install -e '.[ml]'` "
                "or pass `validate_runtime=False` to skip CPU dry-run validation."
            )

    sys_p, usr_p = build_ml_worker_prompt(contract)
    code = await _invoke_local_coder(sys_p, usr_p, config=config)

    # Lightweight CPU shape & training_step self-verification loop:
    # Validates EVERY candidate including the final repair, raising RuntimeError if exhausted.
    if should_validate_torch:
        import torch

        concrete_in = tuple(4 if isinstance(d, str) else int(d) for d in contract.input_shape)
        concrete_out = tuple(4 if isinstance(d, str) else int(d) for d in contract.output_shape)
        if concrete_out[0] != concrete_in[0]:
            concrete_out = (concrete_in[0], *concrete_out[1:])

        max_repairs = 2
        for attempt in range(max_repairs + 1):
            try:
                assert "assert" in code, "Missing explicit `assert` tensor shape check in `forward`"
                ns: dict[str, Any] = {}
                exec(compile(code, contract.target_file, "exec"), ns)  # noqa: S102
                cls = ns[contract.model_class_name]
                instance = cls().to("cpu")
                dummy_x = torch.randn(*concrete_in, device="cpu")
                dummy_y = torch.randn(*concrete_out, device="cpu")
                pred = instance(dummy_x)
                assert tuple(pred.shape) == concrete_out, (
                    f"Output shape {tuple(pred.shape)} != expected {concrete_out}"
                )
                if "lightning" in contract.framework.lower():
                    step_loss = instance.training_step((dummy_x, dummy_y), 0)
                    assert isinstance(step_loss, torch.Tensor) and step_loss.ndim == 0, (
                        "training_step must return a 0-dim scalar Tensor"
                    )
                return code
            except Exception as err:  # noqa: BLE001
                if attempt == max_repairs:
                    raise RuntimeError(
                        f"ML component '{contract.model_class_name}' failed CPU validation "
                        f"after {max_repairs} repair attempt(s): {type(err).__name__}: {err}"
                    ) from err
                repair_prompt = (
                    f"{usr_p}\n\nPREVIOUS ATTEMPT FAILED CPU EXECUTION CHECK:\n{type(err).__name__}: {err}\n"
                    f"Fix `{contract.model_class_name}` (do NOT put LSTM/GRU inside nn.Sequential; keep explicit `assert` shape check) "
                    f"and return ONLY corrected Python code:\n```python\n{code}\n```"
                )
                code = await _invoke_local_coder(sys_p, repair_prompt, config=config)

    return code


def generate_ml_component(
    contract: MLContract,
    *,
    config: OrchestratorConfig | None = None,
) -> str:
    """Synchronously generate ML model/pipeline code adhering strictly to `MLContract`."""
    return asyncio.run(agenerate_ml_component(contract, config=config))


# ---------------------------------------------------------------------------
# Task 4.3: UI & Frontend Worker (React, Vue, Svelte, Flutter, etc. + UX/Audio)
# ---------------------------------------------------------------------------


def build_ui_worker_prompt(
    contract: UIContract,
    visual_spec: VisualSpec | None = None,
) -> tuple[str, str]:
    """Construct system and user prompts injecting `UIContract` + optional `VisualSpec` tokens."""
    sys_prompt = (
        f"You are an expert frontend engineer specializing in {contract.framework} ({contract.language}). "
        "Output ONLY clean, complete, compilable component code with zero prose explanations outside code."
    )
    rules: list[str] = [
        f"Export component `{contract.component_name}` with explicit typed props matching `props_schema`.",
        f"Connect ONLY to the exact `websocket_urls` ({contract.websocket_urls}) and `api_endpoints` ({contract.api_endpoints}).",
        f"Listen explicitly for every event name in `event_listeners`: {contract.event_listeners}.",
    ]
    if "react" in contract.framework.lower():
        rules.extend(
            [
                f"Define `export interface {contract.component_name}Props` matching `props_schema`.",
                "Use React hooks (`useState`, `useEffect`, `useCallback`, `useMemo`) safely and close WebSocket connections in the `useEffect` cleanup return function.",
                "Style cleanly with Tailwind CSS utility classes.",
            ]
        )
    if contract.animations:
        rules.append(f"Include smooth animations/transitions as specified: {contract.animations}.")
    if contract.audio_cues:
        rules.append(
            f"Implement lightweight Web Audio API / audio trigger cues for events: {contract.audio_cues}."
        )

    visual_section = ""
    if visual_spec is not None:
        visual_section = (
            "\nEXTRACTED VISUAL DESIGN SPEC (FROM VISION WORKER):\n"
            f"{visual_spec.model_dump_json(indent=2)}\n"
        )

    rules_block = "\n".join(f"- {r}" for r in rules)
    user_prompt = (
        f"Generate `{contract.target_file}` adhering 100% to this UIContract:\n"
        f"{contract.model_dump_json(indent=2)}\n"
        f"{visual_section}\n"
        f"MANDATORY IMPLEMENTATION RULES:\n{rules_block}\n\n"
        f"Return ONLY valid {contract.language} code."
    )
    return sys_prompt, user_prompt


async def agenerate_ui_component(
    contract: UIContract,
    *,
    visual_spec: VisualSpec | None = None,
    config: OrchestratorConfig | None = None,
) -> str:
    """Asynchronously generate UI component code adhering strictly to `UIContract` (+ optional `VisualSpec`)."""
    sys_p, usr_p = build_ui_worker_prompt(contract, visual_spec=visual_spec)
    return await _invoke_local_coder(sys_p, usr_p, config=config)


def generate_ui_component(
    contract: UIContract,
    *,
    visual_spec: VisualSpec | None = None,
    config: OrchestratorConfig | None = None,
) -> str:
    """Synchronously generate UI component code adhering strictly to `UIContract` (+ optional `VisualSpec`)."""
    return asyncio.run(agenerate_ui_component(contract, visual_spec=visual_spec, config=config))


# ---------------------------------------------------------------------------
# General Coding Worker (CLI, SQL, Rust, Go, C++, DevOps, Scripts, Tests)
# ---------------------------------------------------------------------------


async def agenerate_general_code(
    contract: GeneralCodingContract,
    *,
    config: OrchestratorConfig | None = None,
) -> str:
    """Generate code for any general coding domain (`GeneralCodingContract`)."""
    sys_prompt = (
        f"You are an expert {contract.language} ({contract.framework}) software engineer. "
        "Output ONLY clean, complete, runnable code with zero prose explanations."
    )
    user_prompt = (
        f"Generate `{contract.target_file}` adhering 100% to this contract:\n"
        f"{contract.model_dump_json(indent=2)}\n"
        f"Return ONLY valid {contract.language} code."
    )
    return await _invoke_local_coder(sys_prompt, user_prompt, config=config)


def generate_general_code(
    contract: GeneralCodingContract,
    *,
    config: OrchestratorConfig | None = None,
) -> str:
    """Synchronous wrapper for `agenerate_general_code`."""
    return asyncio.run(agenerate_general_code(contract, config=config))
