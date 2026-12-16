"""Pydantic validation schemas for orchestrator hardware limits, routing rules, and gateway payloads."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FORBIDDEN_LOCAL_ARCHITECT_PREFIXES = ("qwen", "llama", "mistral", "codestral", "deepseek", "ollama/")
SUPPORTED_QUANTS = Literal["Q4_K_M", "Q4_0", "Q5_K_M", "Q8_0"]
OriginType = Literal["cli", "antigravity", "ide"]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "orchestrator_config.yaml"


class HardwareConfig(BaseModel):
    """Hardware and Apple Silicon Metal VRAM + CPU thermal safety boundaries."""

    model_config = ConfigDict(extra="forbid")

    platform: str = Field(min_length=1)
    unified_memory_gb: float = Field(gt=0.0, le=128.0)
    gpu_wired_limit_mb: int = Field(gt=0)
    gpu_wired_limit_gb: float = Field(gt=0.0)
    kv_cache_safety_reserve_gb: float = Field(ge=0.5)
    max_loaded_models: int = Field(ge=1)
    max_cpu_threads: int = Field(default=4, ge=1, le=6)
    model_swap_settle_seconds: float = Field(default=1.2, ge=0.1, le=10.0)
    ollama_base_url: str = Field(pattern=r"^https?://.+")

    @model_validator(mode="after")
    def validate_memory_hierarchy(self) -> HardwareConfig:
        if self.gpu_wired_limit_gb > self.unified_memory_gb:
            raise ValueError(
                f"gpu_wired_limit_gb ({self.gpu_wired_limit_gb}) cannot exceed "
                f"unified_memory_gb ({self.unified_memory_gb})."
            )
        expected_mb = round(self.gpu_wired_limit_gb * 1024)
        if abs(self.gpu_wired_limit_mb - expected_mb) > 1:
            raise ValueError(
                f"gpu_wired_limit_mb ({self.gpu_wired_limit_mb}) does not match "
                f"gpu_wired_limit_gb * 1024 ({expected_mb})."
            )
        return self


class ArchitectConfig(BaseModel):
    """Policy enforcing any available Gemini model in Antigravity as the sole decision-maker."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["antigravity_host"]
    model_family: Literal["gemini"] = "gemini"
    allowed_models: list[str] = Field(default_factory=lambda: ["*"], min_length=1)
    is_decision_maker: bool = True
    require_strict_contract: bool = True

    @field_validator("allowed_models")
    @classmethod
    def validate_allowed_models(cls, models: list[str]) -> list[str]:
        normalized = [m.strip().lower() for m in models if m.strip()]
        if not normalized:
            raise ValueError("allowed_models must contain '*' or at least one Gemini model identifier.")
        local_models = [
            m for m in normalized if m.startswith(FORBIDDEN_LOCAL_ARCHITECT_PREFIXES)
        ]
        if local_models:
            raise ValueError(
                f"Local worker model(s) {local_models} cannot be configured as architect. "
                "Only Gemini models available in Antigravity may act as decision-maker."
            )
        return normalized

    @field_validator("is_decision_maker")
    @classmethod
    def enforce_architect_decision_maker(cls, is_dm: bool) -> bool:
        if is_dm is not True:
            raise ValueError(
                "Antigravity Gemini architect is the sole decision-maker and must have "
                "is_decision_maker=True."
            )
        return is_dm

    def is_model_allowed(self, model_name: str) -> bool:
        """Check whether a runtime Gemini model identifier is permitted as architect."""
        candidate = model_name.strip().lower()
        if not candidate or candidate.startswith(FORBIDDEN_LOCAL_ARCHITECT_PREFIXES):
            return False
        if "*" in self.allowed_models:
            return True
        return candidate in self.allowed_models


class WorkerModelConfig(BaseModel):
    """Configuration and elastic KV-cache boundaries for a single local Ollama worker."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1)
    role: Literal["coder", "vision"]
    domains: list[str] = Field(min_length=1)
    allow_decision_making: bool = False
    quant: SUPPORTED_QUANTS
    estimated_vram_gb: float = Field(gt=0.0)
    default_context: int = Field(default=4096, ge=2048, le=32768)
    max_context: int = Field(ge=2048, le=32768)
    think: bool = False
    temperature: float = Field(ge=0.0, le=2.0)
    keep_alive: str = Field(default="2m", min_length=2)

    @field_validator("model_id")
    @classmethod
    def forbid_deprecated_qwen25(cls, model_id: str) -> str:
        if "qwen2.5" in model_id.lower():
            raise ValueError(
                f"Model '{model_id}' is deprecated in this architecture; "
                "use Qwen 3 14B ('qwen314b-32k:latest') as the local coder."
            )
        return model_id

    @field_validator("allow_decision_making")
    @classmethod
    def forbid_worker_decision_making(cls, allow: bool) -> bool:
        if allow is not False:
            raise ValueError(
                "Local worker decision-making is strictly forbidden (allow_decision_making must be False). "
                "Only Gemini models in Antigravity may make architectural or routing decisions."
            )
        return allow

    @model_validator(mode="after")
    def validate_context_bounds(self) -> WorkerModelConfig:
        if self.default_context > self.max_context:
            raise ValueError(
                f"default_context ({self.default_context}) cannot exceed max_context ({self.max_context})."
            )
        return self

    def estimated_kv_cache_gb(self, context_tokens: int) -> float:
        """Estimate FP16 KV-cache + compute graph footprint to prevent CPU spill / swap freezes."""
        gb_per_1k = 0.14 if self.estimated_vram_gb >= 8.0 else 0.08
        return round((context_tokens / 1024.0) * gb_per_1k, 3)


class WorkersConfig(BaseModel):
    """Registry of specialized local execution workers."""

    model_config = ConfigDict(extra="forbid")

    coder: WorkerModelConfig
    vision: WorkerModelConfig

    @model_validator(mode="after")
    def validate_worker_roles(self) -> WorkersConfig:
        if self.coder.role != "coder":
            raise ValueError(f"coder worker role must be 'coder', got '{self.coder.role}'.")
        if self.vision.role != "vision":
            raise ValueError(f"vision worker role must be 'vision', got '{self.vision.role}'.")
        if not self.coder.model_id.lower().startswith("qwen3"):
            raise ValueError(
                f"coder worker must use a Qwen 3 model, got '{self.coder.model_id}'."
            )
        return self


class OrchestratorConfig(BaseModel):
    """Top-level validated configuration enforcing VRAM ceiling across local workers."""

    model_config = ConfigDict(extra="forbid")

    hardware: HardwareConfig
    architect: ArchitectConfig
    workers: WorkersConfig

    @model_validator(mode="after")
    def validate_vram_budget(self) -> OrchestratorConfig:
        worker_list = [self.workers.coder, self.workers.vision]
        ceiling = self.hardware.gpu_wired_limit_gb
        reserve = self.hardware.kv_cache_safety_reserve_gb

        for worker in worker_list:
            kv_at_max = worker.estimated_kv_cache_gb(worker.max_context)
            effective_overhead = max(reserve, kv_at_max)
            required_gb = round(worker.estimated_vram_gb + effective_overhead, 3)
            if required_gb > ceiling:
                raise ValueError(
                    f"Worker '{worker.model_id}' at max_context={worker.max_context} requires ~{required_gb} GB "
                    f"({worker.estimated_vram_gb} GB weights + {effective_overhead} GB KV/reserve), "
                    f"exceeding gpu_wired_limit_gb ({ceiling} GB) and risking CPU/swap freeze."
                )

        sorted_footprints = sorted((w.estimated_vram_gb for w in worker_list), reverse=True)
        concurrent_models = min(self.hardware.max_loaded_models, len(sorted_footprints))
        concurrent_vram = round(sum(sorted_footprints[:concurrent_models]) + reserve, 3)
        if concurrent_vram > ceiling:
            raise ValueError(
                f"max_loaded_models={self.hardware.max_loaded_models} allows {concurrent_vram} GB "
                f"concurrent VRAM + reserve, exceeding gpu_wired_limit_gb ({ceiling} GB). "
                "Set max_loaded_models=1 to prevent memory swap."
            )
        return self


def load_orchestrator_config(config_path: str | Path | None = None) -> OrchestratorConfig:
    """Load and validate orchestrator_config.yaml from disk."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Orchestrator config file not found at: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle)

    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected YAML mapping at root of {path}, got {type(raw_data).__name__}.")

    return OrchestratorConfig.model_validate(raw_data)


# ---------------------------------------------------------------------------
# Milestone 2: OpenAI-Compatible Gateway & Origin Session Schemas
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    """Single message in an OpenAI-compatible chat conversation."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]]
    images: list[str] | None = None

    def text_content(self) -> str:
        """Extract normalized text string even if content was passed as multimodal blocks."""
        if isinstance(self.content, str):
            return self.content
        parts: list[str] = []
        for item in self.content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)

    def extracted_images(self) -> list[str]:
        """Collect base64/URL image payloads from explicit `images` or OpenAI `image_url` blocks."""
        collected: list[str] = list(self.images or [])
        if isinstance(self.content, list):
            for item in self.content:
                if isinstance(item, dict) and item.get("type") == "image_url":
                    img_obj = item.get("image_url")
                    if isinstance(img_obj, dict) and img_obj.get("url"):
                        collected.append(str(img_obj["url"]))
                    elif isinstance(img_obj, str):
                        collected.append(img_obj)
        return collected


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible `/v1/chat/completions` incoming request body."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(default="auto", min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=16384)
    stream: bool = False
    think: bool | None = None
    target_files: list[str] | None = None


class ChatCompletionChoiceMessage(BaseModel):
    """Assistant message inside a completion choice."""

    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    """Single completion choice conforming to the OpenAI spec."""

    index: int = 0
    message: ChatCompletionChoiceMessage
    finish_reason: Literal["stop", "length", "content_filter"] = "stop"


class ChatCompletionUsage(BaseModel):
    """Token accounting block conforming to the OpenAI spec."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    """Standard OpenAI `/v1/chat/completions` response object."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage


class ModelDescriptor(BaseModel):
    """Single entry returned by `GET /v1/models`."""

    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str
    role: Literal["architect", "coder", "vision"]


class ModelListResponse(BaseModel):
    """Standard OpenAI `GET /v1/models` response container."""

    object: Literal["list"] = "list"
    data: list[ModelDescriptor]


class SessionRecord(BaseModel):
    """Tracked origin-aware session metadata."""

    session_id: str
    origin_id: OriginType
    created_at: float = Field(default_factory=time.time)
    request_count: int = 0
    last_model: str | None = None


class WorkspaceFileUpdate(BaseModel):
    """Structured workspace file edit payload returned to Antigravity origin."""

    path: str
    language: str | None = None
    content: str


class AntigravityOriginResponse(BaseModel):
    """Structured response payload tailored for `X-Origin-Client: antigravity`."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    origin_id: Literal["antigravity"] = "antigravity"
    session_id: str
    model: str
    target_files: list[WorkspaceFileUpdate]
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage
