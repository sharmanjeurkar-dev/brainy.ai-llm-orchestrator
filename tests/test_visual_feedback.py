"""Milestone 4 (Task 4.4) verification: Vision Worker (`qwen3-vl:8b`) mockup parsing & Conditional Vision Gate."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

from agents.orchestrator import UIContract
from agents.vision_agent import (
    aparse_mockup,
    async_handoff_gpu_model,
    async_unload_model,
    should_open_vision_gate,
)
from gateway.schemas import load_orchestrator_config

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
SAMPLE_CARD_PATH = ASSETS_DIR / "sample_card.png"


def _ensure_sample_card_asset() -> Path:
    """Create a deterministic rounded trading status card mockup image (`tests/assets/sample_card.png`)."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (420, 240), color=(241, 245, 249))
    draw = ImageDraw.Draw(img)

    # Dark slate rounded card container (#0f172a) with emerald status pill & action button
    draw.rounded_rectangle((24, 24, 396, 216), radius=18, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.rounded_rectangle((48, 48, 168, 82), radius=12, fill=(16, 185, 129))
    draw.text((62, 58), "LIVE FEED", fill=(255, 255, 255))
    draw.text((48, 104), "BTC-USD  $98,420.50", fill=(248, 250, 252))
    draw.rounded_rectangle((48, 152, 210, 192), radius=10, fill=(59, 130, 246))
    draw.text((76, 165), "Acknowledge", fill=(255, 255, 255))

    img.save(SAMPLE_CARD_PATH, format="PNG")
    return SAMPLE_CARD_PATH


async def test_mockup_parsing() -> None:
    """Verify Conditional Vision Gate rules and live `qwen3-vl:8b` mockup extraction + VRAM release."""
    ui_contract = UIContract(component_name="TradeCard")

    # 1. Verify Conditional Vision Gate logic
    assert should_open_vision_gate(has_images=False, ui_contract=ui_contract, domain="UI") is False
    assert should_open_vision_gate(has_images=True, ui_contract=None, domain="BACKEND") is False
    assert should_open_vision_gate(has_images=True, ui_contract=ui_contract, domain="UI") is True
    assert should_open_vision_gate(has_images=True, ui_contract=None, domain="VISION") is True

    # 2. Parse real sample card image on `qwen3-vl:8b` and verify structured VisualSpec + automatic VRAM release
    card_path = _ensure_sample_card_asset()
    assert card_path.is_file()

    spec = await aparse_mockup(card_path, release_after_parse=True)
    assert spec.primary_bg_color.strip() != ""
    assert spec.border_radius.strip() != ""
    assert len(spec.components) >= 1

    # Verify `qwen3-vl:8b` released GPU memory right after parsing so `qwen314b-32k:latest` can reclaim it cleanly
    config = load_orchestrator_config()
    async with httpx.AsyncClient(base_url=config.hardware.ollama_base_url, timeout=10.0) as client:
        ps_resp = await client.get("/api/ps")
        running_names = {m.get("name") for m in ps_resp.json().get("models", [])}
    assert config.workers.vision.model_id not in running_names, (
        "Vision worker should unload immediately after returning VisualSpec so Coder reclaims VRAM"
    )


async def test_handoff_checks_http_status_and_eviction_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #6: Unload errors raise HTTPStatusError and unconfirmed VRAM eviction raises RuntimeError."""
    import agents.vision_agent as vision_mod

    config = load_orchestrator_config()
    monkeypatch.setattr(vision_mod.asyncio, "sleep", lambda _: _noop_coro())

    # 1. HTTP 500 on unload must raise HTTPStatusError
    err_transport = httpx.MockTransport(
        lambda req: httpx.Response(500, json={"error": "daemon busy"})
        if req.url.path == "/api/generate"
        else httpx.Response(200, json={"models": [{"name": "qwen314b-32k:latest"}]})
    )
    with pytest.raises(httpx.HTTPStatusError):
        await async_handoff_gpu_model("qwen3-vl:8b", config, transport=err_transport)

    with pytest.raises(httpx.HTTPStatusError):
        await async_unload_model("qwen3-vl:8b", config, transport=err_transport)

    # 2. Outgoing model stuck in /api/ps past polling deadline must raise RuntimeError
    stuck_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={})
        if req.url.path == "/api/generate"
        else httpx.Response(200, json={"models": [{"name": "qwen314b-32k:latest"}]})
    )
    with pytest.raises(RuntimeError, match="Timed out waiting for Ollama to evict"):
        await async_handoff_gpu_model("qwen3-vl:8b", config, transport=stuck_transport)


async def _noop_coro() -> None:
    return None


async def test_aparse_mockup_unloads_in_finally_without_masking_parse_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #7: Even if vision JSON parsing fails and cleanup throws, unload runs and original JSONDecodeError propagates."""
    import json
    import agents.vision_agent as vision_mod

    config = load_orchestrator_config()
    card_path = _ensure_sample_card_asset()
    monkeypatch.setattr(vision_mod.asyncio, "sleep", lambda _: _noop_coro())

    unload_called = False

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal unload_called
        if req.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if req.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "NOT VALID JSON {"}})
        if req.url.path == "/api/generate":
            unload_called = True
            return httpx.Response(500, json={"error": "cleanup failed"})
        raise AssertionError(f"Unexpected path: {req.url.path}")

    with pytest.raises(json.JSONDecodeError):
        await aparse_mockup(
            card_path,
            release_after_parse=True,
            config=config,
            transport=httpx.MockTransport(handler),
        )
    assert unload_called is True, "Vision unload must still be attempted in `finally` when JSON parsing fails"


async def test_aparse_mockup_propagates_unload_error_after_successful_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When parsing succeeds, a failed VRAM unload must propagate instead of silently succeeding."""
    import agents.vision_agent as vision_mod

    config = load_orchestrator_config()
    card_path = _ensure_sample_card_asset()
    monkeypatch.setattr(vision_mod.asyncio, "sleep", lambda _: _noop_coro())

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if req.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"content": '{"layout_type": "flex", "primary_bg_color": "#0F172A"}'}},
            )
        if req.url.path == "/api/generate":
            return httpx.Response(500, json={"error": "unload failed"})
        raise AssertionError(f"Unexpected path: {req.url.path}")

    with pytest.raises(httpx.HTTPStatusError):
        await aparse_mockup(
            card_path,
            release_after_parse=True,
            config=config,
            transport=httpx.MockTransport(handler),
        )
