"""Milestone 4 (Task 4.4): Visual UI Perception Worker (`qwen3-vl:8b`) with Conditional Gate & Settled GPU Handoff."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from agents.orchestrator import UIContract
from gateway.schemas import OrchestratorConfig, load_orchestrator_config

logger = logging.getLogger(__name__)


class ComponentNode(BaseModel):
    """Single UI element detected inside a mockup or rendered screenshot."""

    model_config = ConfigDict(extra="allow")

    name: str = Field(min_length=1)
    role: str = Field(default="container", min_length=1)
    styling_notes: str = Field(default="")
    children: list[ComponentNode] = Field(default_factory=list)


class VisualSpec(BaseModel):
    """Structured layout, color, typography, effects, and motion token specification."""

    model_config = ConfigDict(extra="allow")

    layout_type: str = Field(default="flex", min_length=1)
    primary_bg_color: str = Field(min_length=1)
    accent_color: str = Field(default="#3b82f6")
    border_radius: str = Field(min_length=1)
    padding: str = Field(default="16px")
    typography: dict[str, str] = Field(default_factory=dict)
    effects_and_shadows: list[str] = Field(default_factory=list)
    motion_hints: list[str] = Field(default_factory=list)
    components: list[ComponentNode] = Field(min_length=1)


def should_open_vision_gate(
    *,
    has_images: bool,
    ui_contract: UIContract | None = None,
    domain: str | None = None,
) -> bool:
    """Conditional Vision Gate: opens ONLY when images are attached for a UIContract or explicit VISION/UI_AUDIT task."""
    if not has_images:
        return False
    norm_domain = (domain or "").strip().upper()
    return ui_contract is not None or norm_domain in {"VISION", "UI_AUDIT", "UI"}


async def async_handoff_gpu_model(
    target_model: str,
    config: OrchestratorConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[str]:
    """Unload any OTHER resident Ollama model, verify HTTP status, and fail fast if eviction misses deadline."""
    base_url = config.hardware.ollama_base_url
    settle_s = config.hardware.model_swap_settle_seconds
    evicted: list[str] = []

    async with httpx.AsyncClient(base_url=base_url, timeout=30.0, transport=transport) as client:
        ps_resp = await client.get("/api/ps")
        ps_resp.raise_for_status()
        running = ps_resp.json().get("models", [])

        for proc in running:
            proc_name = str(proc.get("name", ""))
            if proc_name and proc_name != target_model:
                unload_resp = await client.post(
                    "/api/generate",
                    json={"model": proc_name, "prompt": "", "keep_alive": 0},
                )
                unload_resp.raise_for_status()
                evicted.append(proc_name)

        if evicted:
            await asyncio.sleep(settle_s)
            # Poll to confirm outgoing model cleared Metal VRAM before next worker starts
            remaining: set[str] = set(evicted)
            for _ in range(6):
                check = await client.get("/api/ps")
                check.raise_for_status()
                still_loaded = {
                    str(m.get("name", "")) for m in check.json().get("models", [])
                }
                remaining = still_loaded & set(evicted)
                if not remaining:
                    break
                await asyncio.sleep(0.3)

            if remaining:
                raise RuntimeError(
                    f"Timed out waiting for Ollama to evict {sorted(remaining)} from Metal VRAM "
                    f"before loading '{target_model}'."
                )

    return evicted


async def async_unload_model(
    model_id: str,
    config: OrchestratorConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Explicitly release a transient model (such as `qwen3-vl:8b`), verify HTTP status, and wait settle interval."""
    async with httpx.AsyncClient(
        base_url=config.hardware.ollama_base_url, timeout=30.0, transport=transport
    ) as client:
        unload_resp = await client.post(
            "/api/generate",
            json={"model": model_id, "prompt": "", "keep_alive": 0},
        )
        unload_resp.raise_for_status()
    await asyncio.sleep(config.hardware.model_swap_settle_seconds)


def _coerce_visual_spec(raw_json_str: str) -> VisualSpec:
    """Normalize flexible vision model JSON keys into strict `VisualSpec` schema."""
    cleaned = raw_json_str.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    data: dict[str, Any] = json.loads(cleaned)

    raw_components = data.get("components") or data.get("component_hierarchy") or []
    normalized_components: list[dict[str, Any]] = []
    if isinstance(raw_components, list):
        for idx, item in enumerate(raw_components):
            if isinstance(item, str):
                normalized_components.append({"name": item, "role": "element"})
            elif isinstance(item, dict):
                normalized_components.append(
                    {
                        "name": str(item.get("name") or item.get("type") or f"Element_{idx + 1}"),
                        "role": str(item.get("role") or item.get("type") or "element"),
                        "styling_notes": str(item.get("styling_notes") or item.get("style") or ""),
                        "children": [
                            {"name": c, "role": "child"} if isinstance(c, str) else c
                            for c in (item.get("children") or [])
                            if isinstance(c, (str, dict))
                        ],
                    }
                )
    if not normalized_components:
        normalized_components = [{"name": "CardContainer", "role": "container"}]

    normalized: dict[str, Any] = {
        "layout_type": str(data.get("layout_type") or data.get("layout") or "flex"),
        "primary_bg_color": str(
            data.get("primary_bg_color")
            or data.get("background_color")
            or data.get("bg_color")
            or "#1e293b"
        ),
        "accent_color": str(data.get("accent_color") or "#3b82f6"),
        "border_radius": str(data.get("border_radius") or "12px"),
        "padding": str(data.get("padding") or "16px"),
        "typography": data.get("typography") if isinstance(data.get("typography"), dict) else {},
        "effects_and_shadows": (
            [str(x) for x in data.get("effects_and_shadows", [])]
            if isinstance(data.get("effects_and_shadows"), list)
            else []
        ),
        "motion_hints": (
            [str(x) for x in data.get("motion_hints", [])]
            if isinstance(data.get("motion_hints"), list)
            else []
        ),
        "components": normalized_components,
    }
    return VisualSpec.model_validate(normalized)


def normalize_visual_gate_output(raw_text: str) -> str:
    """Validate Vision Gate output into bounded `VisualSpec` JSON so raw unvalidated prose never enters UI prompts."""
    try:
        return _coerce_visual_spec(raw_text).model_dump_json(indent=2)
    except Exception:  # noqa: BLE001
        bounded_note = raw_text.strip()[:300]
        fallback = VisualSpec(
            primary_bg_color="#0f172a",
            border_radius="12px",
            components=[ComponentNode(name="ExtractedView", role="container", styling_notes=bounded_note)],
        )
        return fallback.model_dump_json(indent=2)


async def aparse_mockup(
    image_path: str | Path,
    *,
    release_after_parse: bool = True,
    config: OrchestratorConfig | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> VisualSpec:
    """Parse a UI mockup/screenshot on `qwen3-vl:8b` and reliably release VRAM via `finally` when requested."""
    resolved_config = config or load_orchestrator_config()
    vision_worker = resolved_config.workers.vision
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mockup image not found at: {path}")

    encoded_img = base64.b64encode(path.read_bytes()).decode("ascii")

    # 1. Evict coder model cleanly if resident, waiting settle interval so 16 GB RAM never overlaps
    await async_handoff_gpu_model(vision_worker.model_id, resolved_config, transport=transport)

    prompt = (
        "Inspect this UI mockup image and return ONLY a compact JSON object with these keys:\n"
        '{"layout_type": "flex", "primary_bg_color": "#hex", "accent_color": "#hex", '
        '"border_radius": "16px", "padding": "16px", "typography": {}, '
        '"effects_and_shadows": [], "motion_hints": [], '
        '"components": [{"name": "HeaderBadge", "role": "badge", "styling_notes": ""}]}\n'
        "Be brief and output valid JSON only."
    )

    payload: dict[str, Any] = {
        "model": vision_worker.model_id,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [encoded_img],
            }
        ],
        "stream": False,
        "keep_alive": vision_worker.keep_alive,
        "options": {
            "num_ctx": vision_worker.default_context,
            "num_thread": resolved_config.hardware.max_cpu_threads,
            "temperature": vision_worker.temperature,
            "num_predict": 2048,
        },
    }

    had_error = False
    try:
        async with httpx.AsyncClient(
            base_url=resolved_config.hardware.ollama_base_url,
            timeout=180.0,
            transport=transport,
        ) as client:
            resp = await client.post("/api/chat", json=payload)
            resp.raise_for_status()
            msg_obj = resp.json().get("message") or {}
            raw_content = str(msg_obj.get("content", "")).strip()

        return _coerce_visual_spec(raw_content)
    except BaseException:
        had_error = True
        raise
    finally:
        # Always release `qwen3-vl:8b` when requested: preserve upstream errors when
        # inference/parsing failed, but propagate unload failures when parsing succeeded.
        if release_after_parse:
            if had_error:
                try:
                    await async_unload_model(vision_worker.model_id, resolved_config, transport=transport)
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "Best-effort unload of '%s' failed during cleanup",
                        vision_worker.model_id,
                        exc_info=True,
                    )
            else:
                await async_unload_model(vision_worker.model_id, resolved_config, transport=transport)


def parse_mockup(
    image_path: str | Path,
    *,
    release_after_parse: bool = True,
    config: OrchestratorConfig | None = None,
) -> VisualSpec:
    """Synchronous wrapper for `aparse_mockup`."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            aparse_mockup(image_path, release_after_parse=release_after_parse, config=config)
        )
    raise RuntimeError("Event loop already running; await `aparse_mockup(...)` instead.")
