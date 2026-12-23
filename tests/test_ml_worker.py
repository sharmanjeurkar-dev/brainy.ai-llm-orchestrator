"""Milestone 4 (Task 4.2) verification: ML Worker PyTorch Lightning dummy tensor pass & scalar training_step."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

import agents.local_coder as local_coder
from agents.local_coder import agenerate_ml_component
from agents.orchestrator import MLContract


async def test_ml_worker_preflight_reports_missing_optional_ml_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #8: Missing optional `ml` extra fails fast before GPU generation and can be bypassed with validate_runtime=False."""
    contract = MLContract(
        language="python",
        framework="pytorch_lightning",
        target_file="ml/volatility_net.py",
        model_class_name="TemporalVolatilityNet",
        input_shape=(32, 10, 16),
        output_shape=(32, 1),
    )

    coder_called = False

    async def fake_invoke(*args, **kwargs) -> str:
        nonlocal coder_called
        coder_called = True
        return "class TemporalVolatilityNet:\n    pass\n"

    monkeypatch.setattr(local_coder, "_invoke_local_coder", fake_invoke)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name in {"torch", "lightning"} else object())

    with pytest.raises(RuntimeError, match=r"pip install -e '\.\[ml\]'"):
        await agenerate_ml_component(contract, validate_runtime=True)
    assert coder_called is False, "Preflight check must fail before invoking the local GPU coder"

    code = await agenerate_ml_component(contract, validate_runtime=False)
    assert coder_called is True
    assert "TemporalVolatilityNet" in code


async def test_ml_worker_validates_final_repair_and_raises_on_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #5: Every repair candidate (including the final one) must be validated; raise RuntimeError if all fail."""
    contract = MLContract(
        language="python",
        framework="pytorch",
        target_file="ml/tiny_net.py",
        model_class_name="TinyNet",
        input_shape=(4, 8),
        output_shape=(4, 1),
    )

    bad_code = "import torch, torch.nn as nn\nclass TinyNet(nn.Module):\n    def forward(self, x):\n        assert x.ndim == 2\n        return torch.zeros(x.shape[0], 99)\n"
    good_code = "import torch, torch.nn as nn\nclass TinyNet(nn.Module):\n    def forward(self, x):\n        assert x.ndim == 2\n        return torch.zeros(x.shape[0], 1)\n"

    # Case 1: Initial + repair 1 fail, final repair 2 succeeds -> validated and returned
    seq_pass_on_final = iter([bad_code, bad_code, good_code])

    async def fake_pass_final(*args, **kwargs) -> str:
        return next(seq_pass_on_final)

    monkeypatch.setattr(local_coder, "_invoke_local_coder", fake_pass_final)
    validated_code = await agenerate_ml_component(contract)
    assert validated_code == good_code

    # Case 2: All 3 candidates (initial + 2 repairs) fail -> must raise RuntimeError, never return unchecked code
    calls = 0

    async def fake_always_bad(*args, **kwargs) -> str:
        nonlocal calls
        calls += 1
        return bad_code

    monkeypatch.setattr(local_coder, "_invoke_local_coder", fake_always_bad)
    with pytest.raises(RuntimeError, match="failed CPU validation after 2 repair attempt"):
        await agenerate_ml_component(contract)
    assert calls == 3


async def test_ml_worker_pytorch_lightning_execution(tmp_path: Path) -> None:
    """Generate a PyTorch Lightning module on `qwen314b-32k:latest` and run a real (32, 10, 16) tensor pass on CPU."""
    contract = MLContract(
        language="python",
        framework="pytorch_lightning",
        target_file="ml/volatility_net.py",
        model_class_name="TemporalVolatilityNet",
        input_shape=(32, 10, 16),
        output_shape=(32, 1),
        loss_criterion="MSELoss",
        dataloader_interface="torch.utils.data.Dataset",
    )

    generated_code = await agenerate_ml_component(contract)
    ast.parse(generated_code)
    assert "assert" in generated_code, "Generated ML component must enforce explicit tensor shape assertions"

    mod_file = tmp_path / "volatility_net.py"
    mod_file.write_text(generated_code, encoding="utf-8")

    spec = importlib.util.spec_from_file_location("generated_volatility_net", mod_file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["generated_volatility_net"] = module
    spec.loader.exec_module(module)

    model_cls = getattr(module, contract.model_class_name)
    model = model_cls().to("cpu")

    # 1. Execute dummy tensor pass `torch.randn(32, 10, 16)` on CPU (zero Metal GPU contention with Ollama)
    dummy_x = torch.randn(32, 10, 16, device="cpu")
    dummy_y = torch.randn(32, 1, device="cpu")

    out = model(dummy_x)
    assert tuple(out.shape) == (32, 1), f"Expected output shape (32, 1), got {tuple(out.shape)}"

    # 2. Verify PyTorch Lightning `training_step` returns scalar loss
    loss = model.training_step((dummy_x, dummy_y), 0)
    assert isinstance(loss, torch.Tensor), f"Expected Tensor loss, got {type(loss)}"
    assert loss.ndim == 0, f"Expected scalar (0-dim) loss tensor, got shape {tuple(loss.shape)}"
    assert not torch.isnan(loss).item(), "Training loss must not be NaN"
