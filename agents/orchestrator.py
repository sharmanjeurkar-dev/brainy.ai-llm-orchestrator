"""Milestone 3: Stack-Agnostic Contract Schemas, All-Domain Rolling Chunker & Antigravity Host Routing.

Architecture Note:
    Antigravity itself (using whichever Gemini model is active in the user's Antigravity session) is the
    SOLE Architect and Decision-Maker. Python never calls external cloud API keys and never uses regex or
    local Ollama models to guess intents: Antigravity authors `AntigravityIntentDecision` and `SystemContract`
    directly and passes them into these validators and chunkers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, get_args
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gateway.schemas import OrchestratorConfig, WorkerModelConfig, load_orchestrator_config

DomainCategory = Literal[
    "BACKEND",
    "ML",
    "UI",
    "VISION",
    "GENERAL_CODE",
    "SYSTEM_DESIGN",
    "HYBRID",
]
VALID_DOMAIN_CATEGORIES: frozenset[str] = frozenset(get_args(DomainCategory))

_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"})
_SIGNATURE_LINE_RE = re.compile(
    r"^\s*(?:async\s+def\s+\w+|def\s+\w+|class\s+\w+|interface\s+\w+|type\s+\w+|"
    r"export\s+(?:default\s+)?(?:function|const|class|interface)\s+\w+|"
    r"(?:public|private|protected)?\s*(?:class|interface|record)\s+\w+|"
    r"@(?:app|router|GetMapping|PostMapping|RequestMapping)\b.*)",
    re.MULTILINE,
)


def _normalize_route_path(url_or_path: str) -> str:
    """Strip scheme/host from URLs like `ws://localhost:8000/ws/orders` -> `/ws/orders` for contract matching."""
    cleaned = url_or_path.strip()
    if "://" in cleaned:
        parsed = urlparse(cleaned)
        cleaned = parsed.path or "/"
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    return cleaned.rstrip("/") or "/"


def _estimate_tokens(text: str) -> int:
    """Conservative token estimator (~3 chars/token for code & JSON + framing buffer)."""
    return (len(text) // 3) + 128


def _select_context_bucket(needed_tokens: int, worker: WorkerModelConfig) -> int:
    """Pick the smallest power-of-two context bucket for a chunk; fail if it exceeds worker max_context."""
    if needed_tokens > worker.max_context:
        raise ValueError(
            f"Chunk requires ~{needed_tokens} tokens, exceeding '{worker.model_id}' "
            f"safe max_context ({worker.max_context}). Split this contract into smaller file chunks."
        )
    bucket = worker.default_context
    while bucket < needed_tokens and bucket < worker.max_context:
        bucket = min(bucket * 2, worker.max_context)
    return bucket


def extract_interface_summary(generated_text: str, max_chars: int = 750) -> str:
    """Extract compact class/function/route signatures (~200 tokens) to pass continuity into the next chunk."""
    matches = [m.group(0).strip() for m in _SIGNATURE_LINE_RE.finditer(generated_text)]
    if not matches:
        first_lines = [ln.strip() for ln in generated_text.strip().splitlines()[:6] if ln.strip()]
        summary = " | ".join(first_lines)
    else:
        summary = "\n".join(matches)
    return summary[:max_chars]


def _extract_json_payload(raw_output: str | dict[str, Any]) -> dict[str, Any]:
    """Parse JSON authored by Antigravity, stripping optional markdown code fences."""
    if isinstance(raw_output, dict):
        return raw_output
    cleaned = raw_output.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from Antigravity Architect, got {type(parsed).__name__}.")
    return parsed


# ---------------------------------------------------------------------------
# Task 3.1: Stack-Agnostic Architectural Contract Schemas
# ---------------------------------------------------------------------------


class SystemArchitecture(BaseModel):
    """High-level architectural summary authored by the active model in Antigravity."""

    model_config = ConfigDict(extra="forbid")

    overview: str = Field(min_length=5)
    design_decisions: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)


class EndpointSpec(BaseModel):
    """HTTP / RPC endpoint specification inside `BackendContract`."""

    model_config = ConfigDict(extra="forbid")

    method: str = Field(default="GET", min_length=2)
    path: str = Field(min_length=1)
    request_schema: dict[str, str] = Field(default_factory=dict)
    response_schema: dict[str, str] = Field(default_factory=dict)


class WebSocketEventSpec(BaseModel):
    """WebSocket / real-time stream route and typed event payload contract."""

    model_config = ConfigDict(extra="forbid")

    route: str = Field(min_length=1)
    event_name: str = Field(min_length=1)
    direction: Literal["server_to_client", "client_to_server", "bidirectional"] = "server_to_client"
    payload_schema: dict[str, str] = Field(min_length=1)


class BackendContract(BaseModel):
    """Stack-agnostic Backend contract (any language or framework: FastAPI, Django, Spring Boot, Go, Rust, etc.)."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(default="python", min_length=1)
    framework: str = Field(
        default="any",
        min_length=1,
        description="Any backend framework: FastAPI, Django, Flask, Spring Boot, Express, NestJS, Gin, Axum, etc.",
    )
    target_file: str = Field(default="backend/app.py", min_length=1)
    endpoints: list[EndpointSpec] = Field(default_factory=list)
    websocket_events: list[WebSocketEventSpec] = Field(default_factory=list)
    require_heartbeat: bool = True
    require_reconnect_safety: bool = True

    @model_validator(mode="after")
    def ensure_non_empty_backend_spec(self) -> BackendContract:
        if not self.endpoints and not self.websocket_events:
            raise ValueError(
                "BackendContract must define at least one endpoint or real-time WebSocket event."
            )
        return self


class MLContract(BaseModel):
    """Stack-agnostic ML / AI contract (any model architecture or library: PyTorch, TF, JAX, XGBoost, sklearn, etc.)."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(default="python", min_length=1)
    framework: str = Field(
        default="any",
        min_length=1,
        description="Any ML library: pytorch, pytorch_lightning, tensorflow, keras, jax, sklearn, xgboost, etc.",
    )
    target_file: str = Field(default="ml/model.py", min_length=1)
    model_class_name: str = Field(min_length=1)
    input_shape: tuple[int | str, ...] = Field(min_length=2)
    output_shape: tuple[int | str, ...] = Field(min_length=1)
    loss_criterion: str = Field(default="MSELoss", min_length=1)
    dataloader_interface: str = Field(default="Dataset", min_length=1)


class UIContract(BaseModel):
    """Stack-agnostic UI contract (any frontend/mobile stack: React, Vue, Svelte, Angular, Flutter, SwiftUI, etc.)."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(default="typescript", min_length=1)
    framework: str = Field(
        default="any",
        min_length=1,
        description="Any UI stack: React, Vue, Svelte, Angular, Next.js, Flutter, SwiftUI, Jetpack Compose, HTML/CSS, etc.",
    )
    target_file: str = Field(default="ui/Component.tsx", min_length=1)
    component_name: str = Field(min_length=1)
    props_schema: dict[str, str] = Field(default_factory=dict)
    state_hierarchy: list[str] = Field(default_factory=list)
    api_endpoints: list[str] = Field(default_factory=list)
    websocket_urls: list[str] = Field(default_factory=list)
    event_listeners: list[str] = Field(default_factory=list)
    animations: list[str] = Field(
        default_factory=list,
        description="Optional CSS keyframes, spring transitions, hover/active micro-interactions.",
    )
    audio_cues: dict[str, str] = Field(
        default_factory=dict,
        description="Optional event -> Web Audio synth / sound effect triggers (e.g., {'order_filled': 'chime_880hz'}).",
    )


class GeneralCodingContract(BaseModel):
    """General-purpose contract enabling ANY coding domain (CLI, SQL, Rust, C++, Go, DevOps, scripts, etc.)."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(min_length=1)
    framework: str = Field(default="standard_library", min_length=1)
    target_file: str = Field(min_length=1)
    entrypoints: list[str] = Field(min_length=1)
    io_contract: dict[str, str] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)


class SystemContract(BaseModel):
    """Master multi-domain contract enforcing 100% cross-layer alignment before worker code generation."""

    model_config = ConfigDict(extra="forbid")

    system_architecture: SystemArchitecture
    backend_contract: BackendContract | None = None
    ml_contract: MLContract | None = None
    ui_contract: UIContract | None = None
    general_coding_contract: GeneralCodingContract | None = None

    @model_validator(mode="after")
    def validate_cross_domain_consistency(self) -> SystemContract:
        has_any = any(
            c is not None
            for c in (
                self.backend_contract,
                self.ml_contract,
                self.ui_contract,
                self.general_coding_contract,
            )
        )
        if not has_any:
            raise ValueError(
                "SystemContract must populate at least one domain contract "
                "(backend_contract, ml_contract, ui_contract, or general_coding_contract)."
            )

        # Enforce 100% alignment between BackendContract and UIContract routes & WebSocket events
        if self.backend_contract is not None and self.ui_contract is not None:
            be_ws_routes = {_normalize_route_path(ev.route) for ev in self.backend_contract.websocket_events}
            be_ws_events = {ev.event_name for ev in self.backend_contract.websocket_events}
            be_http_paths = {_normalize_route_path(ep.path) for ep in self.backend_contract.endpoints}

            for ui_ws in self.ui_contract.websocket_urls:
                norm_ui_ws = _normalize_route_path(ui_ws)
                if norm_ui_ws not in be_ws_routes:
                    raise ValueError(
                        f"Contract mismatch: ui_contract WebSocket URL '{ui_ws}' ('{norm_ui_ws}') "
                        f"does not match any backend_contract WebSocket route {sorted(be_ws_routes)}."
                    )

            for ui_ep in self.ui_contract.api_endpoints:
                norm_ui_ep = _normalize_route_path(ui_ep)
                if norm_ui_ep not in be_http_paths:
                    raise ValueError(
                        f"Contract mismatch: ui_contract API endpoint '{ui_ep}' ('{norm_ui_ep}') "
                        f"does not match any backend_contract endpoint {sorted(be_http_paths)}."
                    )

            for listener in self.ui_contract.event_listeners:
                if listener not in be_ws_events:
                    raise ValueError(
                        f"Contract mismatch: ui_contract listens for event '{listener}', "
                        f"but backend_contract emits {sorted(be_ws_events)}."
                    )

        return self


# ---------------------------------------------------------------------------
# All-Domain Continuous Rolling Chunk Slicer & Architect Review Handoff
# ---------------------------------------------------------------------------


class WorkChunk(BaseModel):
    """Single context-bounded unit of work sliced for continuous task-by-task GPU execution across ANY domain."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    order: int
    domain: DomainCategory
    worker_model: str
    target_file: str
    scoped_prompt: str
    estimated_input_tokens: int
    max_output_tokens: int
    allocated_context_window: int


class OrchestratorReviewPacket(BaseModel):
    """Structured review bundle returned to Antigravity so the Architect verifies every chunk."""

    model_config = ConfigDict(extra="forbid")

    requires_architect_review: bool = True
    contract_overview: str
    total_chunks: int
    chunk_summaries: list[dict[str, Any]]
    review_checklist: list[str]


def slice_prompt_into_rolling_chunks(
    prompt: str,
    *,
    domain: DomainCategory,
    target_file: str = "output.txt",
    soft_input_token_limit: int = 1800,
    max_output_tokens: int = 1536,
    config: OrchestratorConfig | None = None,
) -> list[WorkChunk]:
    """Slice prompts of ANY domain (BACKEND, ML, UI, VISION, HYBRID, GENERAL_CODE, etc.) into ~4K-safe rolling tasks."""
    resolved_config = config or load_orchestrator_config()
    worker = (
        resolved_config.workers.vision
        if domain == "VISION"
        else resolved_config.workers.coder
    )
    max_chars_per_slice = max(1200, (soft_input_token_limit - 256) * 3)

    if len(prompt) <= max_chars_per_slice:
        in_tok = _estimate_tokens(prompt) + (1024 if domain == "VISION" else 0)
        return [
            WorkChunk(
                chunk_id=f"chunk_01_{domain.lower()}",
                order=1,
                domain=domain,
                worker_model=worker.model_id,
                target_file=target_file,
                scoped_prompt=prompt.strip(),
                estimated_input_tokens=in_tok,
                max_output_tokens=max_output_tokens,
                allocated_context_window=_select_context_bucket(in_tok + max_output_tokens, worker),
            )
        ]

    paragraphs = prompt.splitlines(keepends=True)
    raw_slices: list[str] = []
    current_buf: list[str] = []
    current_len = 0

    for line in paragraphs:
        while len(line) > max_chars_per_slice:
            head, line = line[:max_chars_per_slice], line[max_chars_per_slice:]
            if current_buf:
                raw_slices.append("".join(current_buf).strip())
                current_buf, current_len = [], 0
            raw_slices.append(head.strip())

        if current_len + len(line) > max_chars_per_slice and current_buf:
            raw_slices.append("".join(current_buf).strip())
            current_buf = [line]
            current_len = len(line)
        else:
            current_buf.append(line)
            current_len += len(line)

    if current_buf and "".join(current_buf).strip():
        raw_slices.append("".join(current_buf).strip())

    total_parts = len(raw_slices)
    rolling_chunks: list[WorkChunk] = []
    for idx, text_part in enumerate(raw_slices, start=1):
        framed = (
            f"[CONTINUOUS {domain} TASK {idx}/{total_parts} for `{target_file}`]\n"
            f"Implement this slice cleanly so it composes with prior/subsequent slices:\n\n{text_part}"
        )
        in_tok = _estimate_tokens(framed) + 256
        rolling_chunks.append(
            WorkChunk(
                chunk_id=f"chunk_{idx:02d}_{domain.lower()}_part{idx}",
                order=idx,
                domain=domain,
                worker_model=worker.model_id,
                target_file=target_file,
                scoped_prompt=framed,
                estimated_input_tokens=in_tok,
                max_output_tokens=max_output_tokens,
                allocated_context_window=_select_context_bucket(in_tok + max_output_tokens, worker),
            )
        )
    return rolling_chunks


def decompose_contract_into_chunks(
    contract: SystemContract,
    *,
    has_images: bool = False,
    soft_input_token_limit: int = 1800,
    max_chunk_output_tokens: int = 1800,
    config: OrchestratorConfig | None = None,
) -> list[WorkChunk]:
    """Slice a `SystemContract` into context-bounded tasks; auto-subdivides any oversized sub-contract."""
    resolved_config = config or load_orchestrator_config()
    overview = contract.system_architecture.overview

    chunks: list[WorkChunk] = []

    def _append_or_subdivide(domain: DomainCategory, target_file: str, raw_prompt: str, out_tokens: int) -> None:
        sub_chunks = slice_prompt_into_rolling_chunks(
            raw_prompt,
            domain=domain,
            target_file=target_file,
            soft_input_token_limit=soft_input_token_limit,
            max_output_tokens=out_tokens,
            config=resolved_config,
        )
        for sc in sub_chunks:
            next_order = len(chunks) + 1
            suffix = f"_part{sc.order}" if len(sub_chunks) > 1 else ""
            chunks.append(
                sc.model_copy(
                    update={
                        "chunk_id": f"chunk_{next_order:02d}_{domain.lower()}{suffix}",
                        "order": next_order,
                    }
                )
            )

    if has_images:
        v_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            "Extract structured UI layout, colors, spacing, and component hierarchy JSON from the attached image."
        )
        _append_or_subdivide("VISION", "vision_spec.json", v_prompt, min(1024, max_chunk_output_tokens))

    if contract.backend_contract is not None:
        be_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            f"Generate ONLY `{contract.backend_contract.target_file}` using "
            f"{contract.backend_contract.framework} ({contract.backend_contract.language}) "
            f"adhering strictly to this BackendContract:\n"
            f"{contract.backend_contract.model_dump_json(indent=2)}"
        )
        _append_or_subdivide("BACKEND", contract.backend_contract.target_file, be_prompt, max_chunk_output_tokens)

    if contract.ml_contract is not None:
        ml_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            f"Generate ONLY `{contract.ml_contract.target_file}` using "
            f"{contract.ml_contract.framework} ({contract.ml_contract.language}) "
            f"adhering strictly to this MLContract:\n"
            f"{contract.ml_contract.model_dump_json(indent=2)}"
        )
        _append_or_subdivide("ML", contract.ml_contract.target_file, ml_prompt, max_chunk_output_tokens)

    if contract.ui_contract is not None:
        ui_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            f"Generate ONLY `{contract.ui_contract.target_file}` using "
            f"{contract.ui_contract.framework} ({contract.ui_contract.language}) "
            f"adhering strictly to this UIContract:\n"
            f"{contract.ui_contract.model_dump_json(indent=2)}"
        )
        _append_or_subdivide("UI", contract.ui_contract.target_file, ui_prompt, max_chunk_output_tokens)

    if contract.general_coding_contract is not None:
        gen_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            f"Generate ONLY `{contract.general_coding_contract.target_file}` using "
            f"{contract.general_coding_contract.framework} ({contract.general_coding_contract.language}) "
            f"adhering strictly to this contract:\n"
            f"{contract.general_coding_contract.model_dump_json(indent=2)}"
        )
        _append_or_subdivide(
            "GENERAL_CODE",
            contract.general_coding_contract.target_file,
            gen_prompt,
            max_chunk_output_tokens,
        )

    return chunks


def build_review_packet(
    contract: SystemContract,
    chunk_results: list[dict[str, Any]],
) -> OrchestratorReviewPacket:
    """Create the verification checklist returned to Antigravity for post-worker review."""
    checklist: list[str] = [
        "Verify generated files compile cleanly without syntax or import errors.",
    ]
    if contract.backend_contract and contract.ui_contract:
        checklist.append(
            "Verify UI WebSocket URLs, REST endpoints, and event payload keys match BackendContract 100%."
        )
    if contract.ml_contract:
        checklist.append(
            f"Verify `{contract.ml_contract.model_class_name}` enforces input_shape={contract.ml_contract.input_shape} "
            f"and output_shape={contract.ml_contract.output_shape}."
        )
    return OrchestratorReviewPacket(
        requires_architect_review=True,
        contract_overview=contract.system_architecture.overview,
        total_chunks=len(chunk_results),
        chunk_summaries=[
            {
                "chunk_id": item["chunk_id"],
                "domain": item["domain"],
                "worker_model": item["worker_model"],
                "target_file": item["target_file"],
                "allocated_context_window": item["allocated_context_window"],
            }
            for item in chunk_results
        ],
        review_checklist=checklist,
    )


def build_architect_contract_prompt(user_prompt: str) -> str:
    """Build the JSON-schema contract specification for the active model in Antigravity."""
    schema_json = json.dumps(SystemContract.model_json_schema(), indent=2)
    return (
        "You are the Antigravity Master Architect. Design a complete, unambiguous JSON "
        "SystemContract for the following engineering request before any local worker writes code.\n"
        "Any architecture, language, framework, or ML model is supported. "
        "Ensure frontend and backend routes/events match 100%.\n\n"
        f"USER REQUEST:\n{user_prompt.strip()}\n\n"
        f"REQUIRED JSON SCHEMA:\n{schema_json}\n\n"
        "Respond with valid JSON only."
    )


def parse_and_validate_contract(raw_contract: str | dict[str, Any]) -> SystemContract:
    """Parse raw JSON authored by Antigravity and validate against `SystemContract`."""
    return SystemContract.model_validate(_extract_json_payload(raw_contract))


def generate_contract(
    prompt: str,
    *,
    contract_payload: str | dict[str, Any] | None = None,
    antigravity_host: Callable[[str], str | dict[str, Any]] | None = None,
    config: OrchestratorConfig | None = None,
) -> SystemContract:
    """Validate an Antigravity-authored `SystemContract` (zero external API keys, zero local guessing)."""
    resolved_config = config or load_orchestrator_config()
    if not resolved_config.architect.is_decision_maker:
        raise RuntimeError("Architect decision-making is disabled in configuration.")

    if contract_payload is not None:
        return parse_and_validate_contract(contract_payload)

    if antigravity_host is not None:
        architect_prompt = build_architect_contract_prompt(prompt)
        return parse_and_validate_contract(antigravity_host(architect_prompt))

    raise ValueError(
        "Antigravity is the sole Architect: pass `contract_payload` authored by Antigravity "
        "(or an `antigravity_host` session callback)."
    )


# ---------------------------------------------------------------------------
# Task 3.2: Antigravity-Native Intent Routing (Zero API Keys, Zero Regex)
# ---------------------------------------------------------------------------


class AntigravityIntentDecision(BaseModel):
    """Structured intent classification authored directly by Antigravity."""

    model_config = ConfigDict(extra="forbid")

    domain: DomainCategory
    active_tracks: list[DomainCategory] = Field(min_length=1)
    requires_vision: bool = False


class TaskRouting(BaseModel):
    """Validated routing result mapping an Antigravity decision to safe local workers."""

    model_config = ConfigDict(extra="forbid")

    domain: DomainCategory
    active_tracks: list[str]
    requires_vision: bool = False
    worker_model: str
    vision_model: str | None = None


def build_antigravity_classification_prompt(prompt: str, files: list[str] | None = None) -> str:
    """Build the schema instruction guiding Antigravity's intent decision for any stack or model."""
    file_list = files or []
    schema_json = json.dumps(AntigravityIntentDecision.model_json_schema(), indent=2)
    return (
        "Classify the software engineering intent of the request below into the JSON schema.\n"
        "Any framework, language, or ML architecture is supported across BACKEND, ML, UI, VISION, "
        "GENERAL_CODE, SYSTEM_DESIGN, or HYBRID.\n\n"
        f"ATTACHED FILES: {json.dumps(file_list)}\n"
        f"USER PROMPT:\n{prompt.strip()}\n\n"
        f"REQUIRED JSON SCHEMA:\n{schema_json}\n\n"
        "Respond with valid JSON only."
    )


def classify_intent(
    prompt: str,
    files: list[str] | None = None,
    *,
    contract: SystemContract | None = None,
    antigravity_decision: DomainCategory | dict[str, Any] | str | None = None,
    antigravity_host: Callable[[str], str | dict[str, Any]] | None = None,
    config: OrchestratorConfig | None = None,
) -> TaskRouting:
    """Map Antigravity's architectural decision to the local M5 worker lineup (zero regex, zero API keys)."""
    resolved_config = config or load_orchestrator_config()
    coder_id = resolved_config.workers.coder.model_id
    vision_id = resolved_config.workers.vision.model_id
    has_image_file = any(Path(f).suffix.lower() in _IMAGE_EXTENSIONS for f in (files or []))

    # 1. Derive directly from an Antigravity-authored SystemContract
    if contract is not None:
        contract_tracks: list[DomainCategory] = []
        if contract.backend_contract is not None:
            contract_tracks.append("BACKEND")
        if contract.ml_contract is not None:
            contract_tracks.append("ML")
        if contract.ui_contract is not None:
            contract_tracks.append("UI")
        if contract.general_coding_contract is not None:
            contract_tracks.append("GENERAL_CODE")

        resolved_domain: DomainCategory = (
            "HYBRID" if len(contract_tracks) > 1 else contract_tracks[0]
        )
        return TaskRouting(
            domain=resolved_domain,
            active_tracks=list(contract_tracks),
            requires_vision=has_image_file,
            worker_model=coder_id,
            vision_model=vision_id if has_image_file else None,
        )

    # 2. Direct domain/JSON decision passed down by Antigravity (explicitly recognize domain literals;
    # route all other strings, including markdown-fenced JSON, through `_extract_json_payload`)
    if antigravity_decision is not None:
        if (
            isinstance(antigravity_decision, str)
            and antigravity_decision.strip().upper() in VALID_DOMAIN_CATEGORIES
        ):
            norm = antigravity_decision.strip().upper()
            decision_obj = AntigravityIntentDecision(
                domain=norm,  # type: ignore[arg-type]
                active_tracks=[norm],  # type: ignore[list-item]
                requires_vision=(norm == "VISION" or has_image_file),
            )
        else:
            decision_obj = AntigravityIntentDecision.model_validate(
                _extract_json_payload(antigravity_decision)
            )
    elif antigravity_host is not None:
        cls_prompt = build_antigravity_classification_prompt(prompt, files=files)
        decision_obj = AntigravityIntentDecision.model_validate(
            _extract_json_payload(antigravity_host(cls_prompt))
        )
    else:
        raise ValueError(
            "Antigravity is the sole Decision-Maker: pass `antigravity_decision` or `contract` "
            "from Antigravity (local models and regex guessing are forbidden)."
        )

    needs_vision = decision_obj.requires_vision or has_image_file or decision_obj.domain == "VISION"
    primary_worker = (
        vision_id
        if decision_obj.domain == "VISION"
        else ("antigravity-gemini-architect" if decision_obj.domain == "SYSTEM_DESIGN" else coder_id)
    )
    return TaskRouting(
        domain=decision_obj.domain,
        active_tracks=list(decision_obj.active_tracks),
        requires_vision=needs_vision,
        worker_model=primary_worker,
        vision_model=vision_id if needs_vision else None,
    )
