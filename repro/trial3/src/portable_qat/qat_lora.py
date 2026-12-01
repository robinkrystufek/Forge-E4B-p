"""Fixed-grid INT4 QAT-LoRA wrappers for Gemma mobile-QAT projections.

The base QuantizedLinear module and every original scale stay frozen. The
low-rank update is merged into the dequantized base in the forward pass, then
rounded and clipped on that module's original INT4 grid with an STE.
"""
from __future__ import annotations

import math
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def signed_int4_endpoint_count(codes: torch.Tensor) -> int:
    """Count effective signed INT4 codes at the representable endpoints."""
    if not torch.is_tensor(codes) or codes.is_floating_point():
        raise TypeError("INT4 codes must be an integer tensor")
    if torch.any(codes < -8) or torch.any(codes > 7):
        raise ValueError("INT4 code outside signed range -8..+7")
    return int(((codes == -8) | (codes == 7)).sum().item())


def _fake_quant_fixed(weight: torch.Tensor, scales: torch.Tensor, bits: int,
                      *, forward_dtype: torch.dtype | None = None):
    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported fixed grid INT{bits}")
    scales = scales.to(device=weight.device, dtype=torch.float32)
    if scales.ndim == 1:
        scales = scales.unsqueeze(-1)
    if scales.shape[-1] == 1:
        scales = scales.expand(*scales.shape[:-1], weight.shape[-1])
    elif weight.shape[-1] % scales.shape[-1] == 0:
        scales = scales.repeat_interleave(weight.shape[-1] // scales.shape[-1], dim=-1)
    else:
        raise ValueError("weight scales do not map across the projection input axis")
    if scales.shape != weight.shape or not torch.isfinite(scales).all() or torch.any(scales <= 0):
        raise ValueError("invalid original fixed quantization scales")
    low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    normalized = weight.float() / scales
    clipped = normalized.clamp(low, high)
    codes = torch.round(clipped).to(torch.int8)
    if forward_dtype is None:
        rounded = codes.float() * scales
    else:
        # Gemma QuantizedLinear dequantizes packed codes with
        # `codes.to(x.dtype) * scales.to(x.dtype)`. Preserve that exact
        # projection-dtype multiply in the STE forward while retaining an
        # FP32 latent gradient path.
        rounded = (codes.to(forward_dtype) * scales.to(forward_dtype)).float()
    effective = clipped * scales + (rounded - clipped * scales).detach()
    return effective, codes, normalized


def _ste_srq(values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    from transformers.integrations.gemma_quant import apply_srq
    from .srq_ste import exact_forward_ste
    quantized = apply_srq(values, scale)
    return exact_forward_ste(values, quantized)


class QATLoRALinear(nn.Module):
    """Trainable low-rank delta over an immutable packed Gemma QuantizedLinear."""

    def __init__(self, base: nn.Module, *, rank: int = 16, alpha: float = 32.0,
                 factor_dropout: float = 0.05):
        super().__init__()
        if getattr(base, "num_bits", None) != 4:
            raise ValueError("QAT-LoRA targets must remain original INT4 QuantizedLinear modules")
        if rank < 1 or alpha <= 0 or not 0 <= factor_dropout < 1:
            raise ValueError("invalid LoRA configuration")
        self.base_layer = base
        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.factor_dropout = float(factor_dropout)
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=device,
                                                dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=device,
                                                dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def delta_weight(self, *, stochastic: bool | None = None) -> torch.Tensor:
        use_dropout = self.training if stochastic is None else stochastic
        factor = F.dropout(self.lora_A, p=self.factor_dropout, training=use_dropout)
        return (self.lora_B @ factor) * self.scaling

    def quantized_state(self, *, stochastic: bool | None = None,
                        forward_dtype: torch.dtype | None = None):
        base_weight = self.base_layer._dequantize_weights(dtype=torch.float32).detach()
        candidate = base_weight + self.delta_weight(stochastic=stochastic)
        effective, codes, normalized = _fake_quant_fixed(
            candidate, self.base_layer.weight_scale, self.base_layer.num_bits,
            forward_dtype=forward_dtype,
        )
        from transformers.integrations.gemma_quant import _unpack_int4
        original = _unpack_int4(self.base_layer.weight.detach(), self.base_layer.in_features)
        changed = int(torch.count_nonzero(codes != original).item())
        low, high = -(1 << (self.base_layer.num_bits - 1)), (1 << (self.base_layer.num_bits - 1)) - 1
        clipped = int(((normalized < low) | (normalized > high)).sum().item())
        return effective, codes, normalized, changed, clipped

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = _ste_srq(values, self.base_layer.input_activation_scale)
        effective, _, _, _, _ = self.quantized_state(forward_dtype=values.dtype)
        output = F.linear(values, effective.to(dtype=values.dtype), self.base_layer.bias)
        return _ste_srq(output, self.base_layer.output_activation_scale)


PROJECTION_COUNTS = {
    "q_proj": 42, "k_proj": 24, "v_proj": 24, "o_proj": 42,
    "gate_proj": 42, "up_proj": 42, "down_proj": 42,
}


def install_qat_lora(model: nn.Module, *, rank: int = 16, alpha: float = 32.0,
                     factor_dropout: float = 0.05) -> dict[str, QATLoRALinear]:
    """Wrap and validate the 258 audited Gemma attention/MLP INT4 projections."""
    from transformers.integrations.gemma_quant import QuantizedLinear

    targets: dict[str, QATLoRALinear] = {}
    counts: Counter[str] = Counter()
    for name, module in list(model.named_modules()):
        projection = name.rsplit(".", 1)[-1]
        if (projection not in PROJECTION_COUNTS or ".language_model.layers." not in name
                or not isinstance(module, QuantizedLinear)):
            continue
        wrapped = QATLoRALinear(module, rank=rank, alpha=alpha,
                                factor_dropout=factor_dropout)
        model.set_submodule(name, wrapped)
        targets[name] = wrapped
        counts[projection] += 1
    if dict(counts) != PROJECTION_COUNTS or len(targets) != 258:
        raise RuntimeError(f"INT4 QAT-LoRA target inventory mismatch: {dict(counts)}")
    if any(layer.base_layer.num_bits != 4 for layer in targets.values()):
        raise RuntimeError("a target projection did not retain original INT4 storage")
    return targets


def lora_parameters(targets: dict[str, QATLoRALinear]) -> tuple[nn.Parameter, ...]:
    parameters = tuple(p for _, layer in sorted(targets.items())
                       for p in (layer.lora_A, layer.lora_B))
    if len(parameters) != 2 * len(targets) or any(not p.requires_grad for p in parameters):
        raise RuntimeError("QAT-LoRA optimizer membership is incomplete")
    return parameters


def pack_signed_int4(codes: torch.Tensor) -> torch.Tensor:
    """Pack signed codes using Gemma's low-value-first offset INT4 layout."""
    values = codes.to(torch.int16)
    if values.ndim != 2 or values.shape[-1] % 2:
        raise ValueError("Gemma INT4 projection rows must be two-dimensional and even-width")
    if torch.any(values < -8) or torch.any(values > 7):
        raise ValueError("effective INT4 code outside signed range")
    encoded = (values + 8).to(torch.uint8).reshape(values.shape[0], -1, 2)
    return encoded[..., 0] | (encoded[..., 1] << 4)


def export_effective_int4(targets: dict[str, QATLoRALinear], output_path: str | Path,
                          scale_manifest_path: str | Path) -> dict:
    """Save exact current effective INT4 codes and immutable scale identities."""
    from safetensors.torch import save_file
    from transformers.integrations.gemma_quant import _unpack_int4

    output_path = Path(output_path)
    scale_manifest_path = Path(scale_manifest_path)
    if output_path.exists() or scale_manifest_path.exists():
        raise FileExistsError("effective INT4 checkpoint artifacts are immutable")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scale_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    packed_tensors = {}
    scale_records = []
    aggregate = hashlib.sha256()
    module_entries = []
    for name, layer in sorted(targets.items()):
        _, codes, _, changed, clipped = layer.quantized_state(stochastic=False)
        packed = pack_signed_int4(codes).detach().cpu().contiguous()
        readback = _unpack_int4(packed, layer.base_layer.in_features).to(torch.int8)
        if not torch.equal(readback, codes.detach().cpu().to(torch.int8)):
            raise RuntimeError(f"effective INT4 packing readback mismatch: {name}")
        key = name.replace("/", "_")
        if key in packed_tensors:
            raise ValueError("sanitized projection-name collision")
        packed_tensors[key] = packed
        packed_bytes = packed.numpy().tobytes()
        aggregate.update(name.encode("utf-8") + b"\0" + packed_bytes)
        scale_bytes = layer.base_layer.weight_scale.detach().cpu().contiguous().numpy().tobytes()
        scale_records.append({"module": name,
                              "shape": list(layer.base_layer.weight_scale.shape),
                              "sha256": hashlib.sha256(scale_bytes).hexdigest()})
        module_entries.append({"module": name, "tensor_key": key,
                               "packed_shape": list(packed.shape),
                               "logical_shape": [layer.base_layer.out_features,
                                                 layer.base_layer.in_features],
                               "changed_values": changed, "clipped_values": clipped})
    temporary = output_path.with_name("." + output_path.name + ".tmp")
    scale_temporary = scale_manifest_path.with_name("." + scale_manifest_path.name + ".tmp")
    try:
        save_file(packed_tensors, str(temporary),
                  metadata={"quantization": "Gemma offset-packed signed INT4",
                            "scale_policy": "original fixed scales"})
        os.replace(temporary, output_path)
        scale_doc = {"schema_version": 1, "status": "fixed_original_scales",
                     "projection_count": len(scale_records), "scales": scale_records}
        with scale_temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(scale_doc, stream, indent=2, sort_keys=True)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.link(scale_temporary, scale_manifest_path)
        scale_temporary.unlink()
    finally:
        temporary.unlink(missing_ok=True)
        scale_temporary.unlink(missing_ok=True)
    return {"path": str(output_path.resolve()), "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
            "scale_manifest_path": str(scale_manifest_path.resolve()),
            "scale_manifest_sha256": hashlib.sha256(scale_manifest_path.read_bytes()).hexdigest(),
            "projection_count": len(module_entries), "packed_codes_sha256": aggregate.hexdigest(),
            "pack_roundtrip_mismatches": 0, "modules": module_entries}
