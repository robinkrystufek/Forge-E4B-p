import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch training extra is not installed")
class QATLoRA(unittest.TestCase):
    def test_selected_row_reconstruction_uses_projection_dtype_before_storage_cast(self):
        from portable_qat.sparse_rows import SparseSelectedRows

        latent = torch.tensor([0.1234, 0.3456, -0.4567], dtype=torch.float32)
        scale = torch.tensor(0.17, dtype=torch.float32)
        projected = SparseSelectedRows._fake_quant_dtype(latent, scale, torch.bfloat16)
        expected = (torch.clamp(torch.round(latent / scale), -2, 1)
                    .to(torch.bfloat16) * scale.to(torch.bfloat16)).float()
        self.assertTrue(torch.equal(projected, expected))
        self.assertFalse(torch.equal(
            projected, SparseSelectedRows._fake_quant_dtype(latent, scale, torch.float32)))

    def test_srq_activation_ste_preserves_exact_bfloat16_forward_and_identity_gradient(self):
        from transformers.integrations.gemma_quant import apply_srq
        from portable_qat.qat_lora import _ste_srq

        values = torch.linspace(-4.0, 4.0, 257, dtype=torch.float32).to(torch.bfloat16)
        values.requires_grad_()
        scale = torch.tensor(0.073, dtype=torch.float32)
        expected = apply_srq(values.detach(), scale)
        actual = _ste_srq(values, scale)
        self.assertTrue(torch.equal(actual.detach(), expected))
        gradient = torch.autograd.grad(actual.float().sum(), values)[0]
        self.assertTrue(torch.equal(gradient, torch.ones_like(values)))

    def test_fixed_grid_zero_delta_gradients_and_original_scale(self):
        from transformers.integrations.gemma_quant import QuantizedLinear
        from portable_qat.qat_lora import QATLoRALinear

        torch.manual_seed(451)
        base = QuantizedLinear(8, 4, bias=False, num_bits=4)
        base.weight_scale.data.fill_(0.25)
        base.input_activation_scale.data.fill_(0.25)
        base.output_activation_scale.data.fill_(0.5)
        layer = QATLoRALinear(base, rank=2, alpha=4, factor_dropout=0.0)
        inputs = torch.randn(3, 8)
        original_weight = base.weight.detach().clone()
        original_scale = base.weight_scale.detach().clone()
        with torch.no_grad():
            expected = base(inputs)
            actual = layer(inputs)
        self.assertTrue(torch.equal(expected, actual))

        with torch.no_grad():
            layer.lora_A.zero_()
            layer.lora_B.zero_()
            layer.lora_A[0, 0] = 1.0
            layer.lora_B[0, 0] = 0.16
        _, codes, _, changed, _ = layer.quantized_state(stochastic=False)
        self.assertGreater(changed, 0)
        self.assertEqual(int(codes[0, 0]), -7)
        self.assertTrue(torch.equal(base.weight, original_weight))
        self.assertTrue(torch.equal(base.weight_scale, original_scale))

        with torch.no_grad():
            layer.lora_A.normal_(0, 0.1)
            layer.lora_B.normal_(0, 0.1)
        loss = layer(inputs).square().mean()
        loss.backward()
        self.assertGreater(float(layer.lora_A.grad.norm()), 0.0)
        self.assertGreater(float(layer.lora_B.grad.norm()), 0.0)
        self.assertTrue(all(not p.requires_grad for p in base.parameters()))

    def test_zero_delta_matches_source_projection_dtype_dequantization(self):
        from transformers.integrations.gemma_quant import QuantizedLinear
        from portable_qat.qat_lora import QATLoRALinear

        torch.manual_seed(7103)
        base = QuantizedLinear(16, 8, bias=False, num_bits=4)
        base.weight_scale.data.fill_(0.173)
        base.input_activation_scale.data.fill_(0.071)
        base.output_activation_scale.data.fill_(0.093)
        layer = QATLoRALinear(base, rank=2, alpha=4, factor_dropout=0.0)
        for dtype in (torch.bfloat16, torch.float16):
            inputs = torch.linspace(-2.0, 2.0, 48).reshape(3, 16).to(dtype)
            with torch.no_grad():
                expected_weight = base._dequantize_weights(dtype)
                actual_weight, _, _, _, _ = layer.quantized_state(forward_dtype=dtype)
                self.assertTrue(torch.equal(actual_weight.to(dtype), expected_weight))
                expected = base(inputs)
                actual = layer(inputs)
            self.assertTrue(torch.equal(expected, actual))

    def test_grid_rejects_bad_scales_and_counts(self):
        from portable_qat.qat_lora import _fake_quant_fixed, PROJECTION_COUNTS
        values = torch.tensor([[0.0, 0.1]])
        with self.assertRaises(ValueError):
            _fake_quant_fixed(values, torch.tensor([[0.0]]), 4)
        self.assertEqual(sum(PROJECTION_COUNTS.values()), 258)

    def test_signed_int4_endpoint_saturation_uses_minus8_and_plus7(self):
        from portable_qat.qat_lora import signed_int4_endpoint_count

        codes = torch.tensor([-8, -7, -2, 1, 6, 7], dtype=torch.int8)
        self.assertEqual(signed_int4_endpoint_count(codes), 2)
        with self.assertRaises(ValueError):
            signed_int4_endpoint_count(torch.tensor([-9, 8], dtype=torch.int8))


if __name__ == "__main__":
    unittest.main()
