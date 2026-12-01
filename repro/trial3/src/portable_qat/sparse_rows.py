"""Sparse fixed-grid selected-row fake quantization for the G1 optimizer.

This module owns only the selected main embedding/tied-head row and its 42
per-layer rows. The frozen model remains external and is passed to the lookup
helpers, so no untargeted table is materialized or made trainable here.
PyTorch is an optional training dependency; CPU G0 tooling does not import it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised through the missing-dependency test
    torch = None
    nn = None


MAIN_TABLE = "model.language_model.embed_tokens.embedding_quantized"
PER_LAYER_PREFIX = "model.language_model.embed_tokens_per_layer.embedding_quantized#slab"


if nn is None:
    class SparseSelectedRows:
        def __init__(self, *args, **kwargs):
            raise ImportError("SparseSelectedRows requires the training extra: PyTorch")
else:
    class SparseSelectedRows(nn.Module):
        """Trainable FP32 latents for one main row and 42 layer rows."""

        def __init__(self, document, *, token_id=256012, mapping_sha256=None):
            super().__init__()
            if not isinstance(document, Mapping) or document.get("schema") != "portable-int2-rows-v1":
                raise ValueError("unsupported selected-row artifact")
            if mapping_sha256 is not None and document.get("mapping_sha256") != mapping_sha256:
                raise ValueError("selected-row mapping identity mismatch")
            entries = document.get("rows")
            if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
                raise ValueError("selected-row records are missing")
            by_name = {}
            for entry in entries:
                if not isinstance(entry, Mapping) or entry.get("token_id") != token_id:
                    raise ValueError("selected-row token identity mismatch")
                name = entry.get("table")
                if not isinstance(name, str) or name in by_name:
                    raise ValueError("duplicate or invalid selected-row table")
                by_name[name] = entry
            expected = {MAIN_TABLE, *(f"{PER_LAYER_PREFIX}{i}" for i in range(42))}
            if set(by_name) != expected:
                raise ValueError("expected one main row and exactly 42 per-layer rows")
            main = by_name[MAIN_TABLE]
            layers = [by_name[f"{PER_LAYER_PREFIX}{i}"] for i in range(42)]
            self.token_id = int(token_id)
            self.mapping_sha256 = str(document["mapping_sha256"])
            main_scale = float(main["original_scale"])
            layer_scales = [float(row["original_scale"]) for row in layers]
            if any(not torch.isfinite(torch.tensor(s)) or s <= 0 for s in [main_scale, *layer_scales]):
                raise ValueError("original fixed scales must be finite and positive")
            for entry, scale in [(main, main_scale), *zip(layers, layer_scales)]:
                latent = torch.as_tensor(entry["latent_row"], dtype=torch.float32)
                original = torch.as_tensor(entry["original_codes"], dtype=torch.int16)
                projected = torch.as_tensor(entry["effective_codes"], dtype=torch.int16)
                if (latent.ndim != 1 or not torch.isfinite(latent).all()
                        or original.shape != latent.shape or projected.shape != latent.shape
                        or torch.any(original < -2) or torch.any(original > 1)):
                    raise ValueError("invalid INT2 row artifact geometry or codes")
                expected = torch.clamp(torch.round(latent / scale), min=-2, max=1).to(torch.int16)
                if not torch.equal(projected, expected):
                    raise ValueError("stored projected codes differ from latent values and original scale")
            self.main_latent = nn.Parameter(torch.as_tensor(main["latent_row"], dtype=torch.float32).clone())
            self.layer_latent = nn.Parameter(torch.as_tensor([r["latent_row"] for r in layers], dtype=torch.float32).clone())
            if self.main_latent.ndim != 1 or self.layer_latent.ndim != 2 or self.layer_latent.shape[0] != 42:
                raise ValueError("invalid selected-row latent dimensions")
            if not torch.isfinite(self.main_latent).all() or not torch.isfinite(self.layer_latent).all():
                raise ValueError("selected-row latent values must be finite")
            self.register_buffer("_main_scale", torch.tensor(main_scale, dtype=torch.float32))
            self.register_buffer("_layer_scales", torch.tensor(layer_scales, dtype=torch.float32))

        @staticmethod
        def _fake_quant(latent, scales):
            scale = scales
            while scale.ndim < latent.ndim:
                scale = scale.unsqueeze(-1)
            codes = torch.clamp(torch.round(latent / scale), min=-2, max=1)
            quantized = codes * scale
            # Exact fixed-grid forward value and identity straight-through gradient.
            return latent + (quantized - latent).detach()

        @staticmethod
        def _fake_quant_dtype(latent, scales, dtype):
            """Match Gemma QuantizedEmbedding/Linear multiply order in the model dtype."""
            scale = scales
            while scale.ndim < latent.ndim:
                scale = scale.unsqueeze(-1)
            codes = torch.clamp(torch.round(latent / scale), min=-2, max=1)
            quantized = codes.to(dtype) * scale.to(dtype)
            return latent + (quantized.to(latent.dtype) - latent).detach()

        def main_row(self):
            return self._fake_quant(self.main_latent, self._main_scale)

        def per_layer_rows(self):
            return self._fake_quant(self.layer_latent, self._layer_scales)

        def replace_input_lookup(self, token_ids, base_values, *, scalar_embed_scale=1.0):
            """Replace selected IDs in a frozen main embedding lookup result."""
            if base_values.shape[:-1] != token_ids.shape or base_values.shape[-1] != self.main_latent.numel():
                raise ValueError("main lookup shape does not match token IDs")
            selected = token_ids == self.token_id
            row = self._fake_quant_dtype(self.main_latent, self._main_scale, base_values.dtype)
            replacement = row.to(device=base_values.device, dtype=base_values.dtype) * scalar_embed_scale
            return torch.where(selected.unsqueeze(-1), replacement, base_values)

        def replace_per_layer_lookup(self, slab_index, token_ids, base_values, *, scalar_embed_scale=1.0):
            """Replace one selected ID in a frozen per-layer embedding lookup."""
            if type(slab_index) is not int or not 0 <= slab_index < 42:
                raise ValueError("per-layer slab index must be in [0, 42)")
            row = self._fake_quant_dtype(self.layer_latent[slab_index], self._layer_scales[slab_index], base_values.dtype)
            if base_values.shape[:-1] != token_ids.shape or base_values.shape[-1] != row.numel():
                raise ValueError("per-layer lookup shape does not match token IDs")
            selected = token_ids == self.token_id
            replacement = row.to(device=base_values.device, dtype=base_values.dtype) * scalar_embed_scale
            return torch.where(selected.unsqueeze(-1), replacement, base_values)

        def replace_all_per_layer_lookup(self, token_ids, base_values, *, scalar_embed_scale=1.0):
            """Replace the packed concatenation of all 42 selected PLE rows."""
            rows = self._fake_quant_dtype(self.layer_latent, self._layer_scales, base_values.dtype)
            width = rows.shape[-1]
            if base_values.shape[:-1] != token_ids.shape or base_values.shape[-1] != 42 * width:
                raise ValueError("concatenated per-layer lookup shape does not match 42 rows")
            selected = token_ids == self.token_id
            replacement = rows.reshape(-1).to(device=base_values.device, dtype=base_values.dtype) * scalar_embed_scale
            return torch.where(selected.unsqueeze(-1), replacement, base_values)

        def selected_head_logit(self, hidden_states, *, input_activation_scale=None,
                                output_activation_scale=None, bias=None):
            """Compute this row's output logit using Gemma QuantizedLinear SRQ semantics."""
            values = hidden_states
            if input_activation_scale is not None:
                from transformers.integrations.gemma_quant import apply_srq
                values = apply_srq(values, input_activation_scale)
            row = self._fake_quant_dtype(self.main_latent, self._main_scale, values.dtype).to(device=values.device, dtype=values.dtype)
            selected = torch.sum(values * row, dim=-1)
            if bias is not None:
                selected = selected + bias[self.token_id].to(device=selected.device, dtype=selected.dtype)
            if output_activation_scale is not None:
                from transformers.integrations.gemma_quant import apply_srq
                selected = apply_srq(selected, output_activation_scale)
            return selected

        def replace_tied_head_logit(self, hidden_states, base_logits, *,
                                    input_activation_scale=None, output_activation_scale=None, bias=None):
            """Use the same selected effective row for its tied vocabulary logit."""
            if hidden_states.shape[:-1] != base_logits.shape[:-1] or hidden_states.shape[-1] != self.main_latent.numel():
                raise ValueError("hidden states and logits have incompatible shapes")
            selected_logit = self.selected_head_logit(
                hidden_states, input_activation_scale=input_activation_scale,
                output_activation_scale=output_activation_scale, bias=bias)
            result = base_logits.clone()
            result[..., self.token_id] = selected_logit.to(dtype=base_logits.dtype)
            return result

        def trainable_rows(self):
            """Return the only optimizer parameters: main and 42 layer latents."""
            return (self.main_latent, self.layer_latent)
