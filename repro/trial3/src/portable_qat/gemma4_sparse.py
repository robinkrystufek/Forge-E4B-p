"""Actual Gemma 4 mobile-QAT binding for the sparse Trial 3 rows."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .sparse_rows import SparseSelectedRows


def install_per_layer_scale_loader_patch() -> None:
    """Resize only Gemma's PLE scale-group axis before checkpoint tensors load."""
    from transformers.integrations.gemma_quant import QuantizedEmbedding
    from transformers.quantizers.quantizer_gemma import GemmaQuantizer

    if getattr(GemmaQuantizer, "_trial3_ple_scale_patch", False):
        return
    original = GemmaQuantizer._process_model_before_weight_loading

    def process_before_weight_loading(self, model, **kwargs):
        original(self, model, **kwargs)
        groups = int(model.config.get_text_config().num_hidden_layers)
        module = next((m for n, m in model.named_modules()
                       if n.endswith("embed_tokens_per_layer") and isinstance(m, QuantizedEmbedding)), None)
        if module is None:
            raise RuntimeError("Gemma mobile-QAT PLE embedding was not quantized")
        scale = getattr(module, "embedding_scale", None)
        if not isinstance(scale, torch.nn.Parameter) or scale.ndim != 2:
            raise TypeError("Gemma PLE embedding scale must be a rank-two parameter")
        if scale.shape[1] != groups:
            module.embedding_scale = torch.nn.Parameter(
                torch.empty((scale.shape[0], groups), dtype=scale.dtype, device=scale.device),
                requires_grad=False)

    GemmaQuantizer._process_model_before_weight_loading = process_before_weight_loading
    GemmaQuantizer._trial3_ple_scale_patch = True


class Gemma4SparseRowsBinding:
    """Route one trainable row set through Gemma input, PLE and output-head paths."""

    def __init__(self, model, rows: SparseSelectedRows):
        self.model = model
        self.rows = rows
        self.input = model.get_input_embeddings()
        self.output = model.get_output_embeddings()
        per_layer = [(name, module) for name, module in model.named_modules()
                     if name.endswith("embed_tokens_per_layer")]
        if len(per_layer) != 1:
            raise ValueError(f"expected one Gemma PLE embedding module, found {len(per_layer)}")
        self.per_layer_name, self.ple = per_layer[0]
        self._validate_layout()
        self.handles = [
            self.input.register_forward_hook(self._input_hook),
            self.ple.register_forward_hook(self._ple_hook),
            self.output.register_forward_hook(self._output_hook),
        ]

    def _validate_layout(self):
        token = self.rows.token_id
        if getattr(self.input, "num_bits", None) != 2 or getattr(self.output, "num_bits", None) != 2:
            raise ValueError("main embedding and output head must retain original INT2 storage")
        if getattr(self.ple, "num_bits", None) != 2:
            raise ValueError("per-layer embedding must retain original INT2 storage")
        if self.input.embedding_dim != self.rows.main_latent.numel():
            raise ValueError("main embedding width differs from selected row")
        if self.output.in_features != self.rows.main_latent.numel():
            raise ValueError("output-head input width differs from selected main row")
        if self.output.out_features <= token:
            raise ValueError("output-head vocabulary omits the selected token")
        if self.ple.embedding_dim != self.rows.layer_latent.numel():
            raise ValueError("PLE flattened width differs from 42 selected rows")
        if not torch.equal(self.input.embedding_quantized[token], self.output.weight[token]):
            raise ValueError("selected source INT2 embedding/head rows are not byte-identical")
        input_scale = self.input.embedding_scale[token].reshape(-1)
        head_scale = self.output.weight_scale[token].reshape(-1)
        if input_scale.numel() != 1 or head_scale.numel() != 1 or not torch.equal(input_scale, head_scale):
            raise ValueError("selected embedding/head fixed scales differ")
        if not torch.equal(input_scale.float().reshape(()), self.rows._main_scale.to(input_scale.device).reshape(())):
            raise ValueError("selected main row scale differs from G0 mapping")
        ple_scales = self.ple.embedding_scale[token].reshape(-1)
        if ple_scales.numel() != 42 or not torch.equal(ple_scales.float(), self.rows._layer_scales.to(ple_scales.device)):
            raise ValueError("the 42 fixed PLE scale groups differ from G0 mapping order")
        if not isinstance(self.input.output_dtype, torch.dtype):
            raise TypeError("QuantizedEmbedding does not expose an output dtype")

    def _input_hook(self, module, args, output):
        token_ids = args[0]
        return self.rows.replace_input_lookup(token_ids, output,
                                               scalar_embed_scale=module.scalar_embed_scale)

    def _ple_hook(self, module, args, output):
        token_ids = args[0]
        return self.rows.replace_all_per_layer_lookup(token_ids, output,
                                                       scalar_embed_scale=module.scalar_embed_scale)

    def _output_hook(self, module, args, output):
        hidden = args[0]
        return self.rows.replace_tied_head_logit(
            hidden, output,
            input_activation_scale=module.input_activation_scale,
            output_activation_scale=module.output_activation_scale,
            bias=module.bias,
        )

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def evidence(self):
        return {
            "input_module": type(self.input).__name__,
            "ple_module": type(self.ple).__name__,
            "output_module": type(self.output).__name__,
            "configured_tie_word_embeddings": bool(self.model.config.tie_word_embeddings),
            "selected_input_head_packed_row_equal": True,
            "selected_input_head_scale_equal": True,
            "ple_scale_group_count": 42,
            "main_output_scalar_scale": float(self.input.scalar_embed_scale),
            "input_output_dtype": str(self.input.output_dtype),
            "head_dtype": str(self.output.weight.dtype),
            "trainable_parameters": sum(p.numel() for p in self.rows.trainable_rows()),
            "optimizer_parameters": 2,
            "shared_selected_latent_for_input_ple_and_head": True,
        }


def chunked_completion_loss(model, binding: Gemma4SparseRowsBinding, input_ids, labels,
                            *, attention_mask=None, vocab_chunk_size=8192,
                            include_selected_head=True, head_substitution_observer=None):
    """Causal completion CE streamed over the vocabulary, preserving full-head gradients."""
    if input_ids.ndim != 2 or labels.shape != input_ids.shape:
        raise ValueError("input_ids and labels must have matching [batch, sequence] shape")
    if vocab_chunk_size < 1:
        raise ValueError("vocab_chunk_size must be positive")
    outputs = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    batch_size = input_ids.shape[0]
    hidden = outputs.last_hidden_state[:, :-1, :]
    target_ids = labels[:, 1:]
    mask = target_ids.ne(-100)
    if not mask.any():
        raise ValueError("completion loss has no supervised tokens")
    per_example_tokens = mask.sum(dim=-1)
    if torch.any(per_example_tokens == 0):
        raise ValueError("every training example must contain supervised completion tokens")
    flattened_mask = mask.reshape(-1)
    hidden = hidden.reshape(-1, hidden.shape[-1])[flattened_mask]
    targets = target_ids.reshape(-1)[flattened_mask]
    example_ids = torch.arange(batch_size, device=input_ids.device).unsqueeze(1).expand_as(mask).reshape(-1)[flattened_mask]
    head = binding.output
    vocab_size = head.out_features
    if torch.any(targets < 0) or torch.any(targets >= vocab_size):
        raise ValueError("supervised target is outside output-head vocabulary")
    from transformers.integrations.gemma_quant import _unpack_int2, _unpack_int4, apply_srq

    x = apply_srq(hidden, head.input_activation_scale)
    log_partition = None
    target_logits = torch.zeros((targets.numel(),), device=x.device, dtype=torch.float32)
    cap = model.config.get_text_config().final_logit_softcapping

    for start in range(0, vocab_size, vocab_chunk_size):
        end = min(start + vocab_chunk_size, vocab_size)

        def project(hidden_chunk, main_latent, start=start, end=end):
            packed = head.weight[start:end]
            if head.num_bits == 2:
                integer = _unpack_int2(packed, head.in_features)
            elif head.num_bits == 4:
                integer = _unpack_int4(packed, head.in_features)
            else:
                integer = packed
            weight = integer.to(hidden_chunk.dtype) * head.weight_scale[start:end].to(hidden_chunk.dtype)
            token = binding.rows.token_id
            if include_selected_head and start <= token < end:
                effective = binding.rows._fake_quant_dtype(main_latent, binding.rows._main_scale,
                                                            hidden_chunk.dtype)
                if head_substitution_observer is not None:
                    head_substitution_observer(token, start, end, effective, hidden_chunk.dtype)
                local = token - start
                weight = torch.cat((weight[:local], effective.to(weight.dtype).unsqueeze(0),
                                    weight[local + 1:]), dim=0)
            bias = head.bias[start:end] if head.bias is not None else None
            logits = F.linear(hidden_chunk, weight, bias)
            logits = apply_srq(logits, head.output_activation_scale)
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            return logits

        logits = checkpoint(project, x, binding.rows.main_latent, use_reentrant=False)
        logits32 = logits.float()
        chunk_partition = torch.logsumexp(logits32, dim=-1)
        log_partition = chunk_partition if log_partition is None else torch.logaddexp(log_partition, chunk_partition)
        in_chunk = (targets >= start) & (targets < end)
        if in_chunk.any():
            picked = logits32.gather(1, (targets - start).clamp(0, end - start - 1).unsqueeze(1)).squeeze(1)
            target_logits = torch.where(in_chunk, picked, target_logits)

    token_losses = log_partition - target_logits
    example_loss_sums = torch.zeros(batch_size, device=token_losses.device, dtype=token_losses.dtype)
    example_loss_sums = example_loss_sums.index_add(0, example_ids, token_losses)
    return (example_loss_sums / per_example_tokens.to(token_losses.dtype)).mean()


def export_effective_selected_rows(rows: SparseSelectedRows, output_dir: Path, *, source_model_sha256: str,
                                  status: str = "G1_DIAGNOSTIC_NOT_G2_CHECKPOINT"):
    """Write exact effective INT2 codes/scales and a hash-bound local checkpoint manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        main_codes = torch.clamp(torch.round(rows.main_latent / rows._main_scale), -2, 1).to(torch.int8)
        layer_scales = rows._layer_scales.unsqueeze(-1)
        layer_codes = torch.clamp(torch.round(rows.layer_latent / layer_scales), -2, 1).to(torch.int8)
        if not torch.equal(main_codes, torch.clamp(torch.round(rows.main_row() / rows._main_scale), -2, 1).to(torch.int8)):
            raise ValueError("main effective codes differ from forward codes")
        if not torch.equal(layer_codes, torch.clamp(torch.round(rows.per_layer_rows() / layer_scales), -2, 1).to(torch.int8)):
            raise ValueError("PLE effective codes differ from forward codes")
    from safetensors.torch import save_file
    tensor_path = output_dir / "effective_selected_rows.safetensors"
    save_file({"main_codes": main_codes.cpu().contiguous(),
               "per_layer_codes": layer_codes.cpu().contiguous(),
               "main_scale": rows._main_scale.detach().cpu().reshape(1).contiguous(),
               "per_layer_scales": rows._layer_scales.detach().cpu().contiguous()}, str(tensor_path),
              metadata={"format": "pt", "quantization": "signed-int2-values-in-int8-container"})
    digest = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "status": status,
        "token_id": rows.token_id,
        "mapping_sha256": rows.mapping_sha256,
        "source_model_sha256": source_model_sha256,
        "main_shape": list(main_codes.shape),
        "per_layer_shape": list(layer_codes.shape),
        "fixed_scales_changed": False,
        "main_code_sha256": hashlib.sha256(main_codes.cpu().contiguous().numpy().tobytes()).hexdigest(),
        "per_layer_code_sha256": hashlib.sha256(layer_codes.cpu().contiguous().numpy().tobytes()).hexdigest(),
        "tensor_file": tensor_path.name,
        "tensor_file_sha256": digest,
        "dtype": "int8 container; logical code range [-2,1]",
        "logical_scale_axis": "one fixed main row scale and one fixed scale per PLE slab",
    }
    manifest_path = output_dir / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
