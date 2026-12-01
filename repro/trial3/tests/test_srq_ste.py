import unittest

import torch

from portable_qat.srq_ste import install_transformers_srq_ste


class SRQSTE(unittest.TestCase):
    def test_activation_forward_is_exact_and_backward_is_identity(self):
        from transformers.integrations import gemma_quant

        original = gemma_quant.apply_srq
        values = torch.tensor([0.11, -0.23, 0.36, 24.0], dtype=torch.float32,
                              requires_grad=True)
        scale = torch.tensor(0.125)
        expected = original(values.detach(), scale)
        self.assertEqual(torch.count_nonzero(torch.autograd.grad(
            original(values, scale).sum(), values)[0]).item(), 0)

        restore = install_transformers_srq_ste()
        try:
            actual = gemma_quant.apply_srq(values, scale)
            self.assertTrue(torch.equal(actual.detach(), expected))
            self.assertEqual(float((actual.detach() - expected).abs().max()), 0.0)
            gradient = torch.autograd.grad(actual.sum(), values)[0]
            self.assertTrue(torch.equal(gradient, torch.ones_like(values)))
            self.assertTrue(gemma_quant.apply_srq is not original)
        finally:
            restore()
        self.assertIs(gemma_quant.apply_srq, original)

    def test_zero_scale_noop_forward_keeps_identity_gradient(self):
        from transformers.integrations import gemma_quant

        values = torch.tensor([0.1, -0.2], requires_grad=True)
        restore = install_transformers_srq_ste()
        try:
            output = gemma_quant.apply_srq(values, torch.tensor(0.0))
            self.assertTrue(torch.equal(output.detach(), values.detach()))
            self.assertTrue(torch.equal(torch.autograd.grad(output.sum(), values)[0],
                                        torch.ones_like(values)))
        finally:
            restore()

    def test_install_restore_preserves_pre_patch_callable_identity(self):
        from transformers.integrations import gemma_quant
        from portable_qat.srq_ste import install_transformers_srq_ste_with_original

        before = gemma_quant.apply_srq
        captured, restore = install_transformers_srq_ste_with_original()
        self.assertIs(captured, before)
        self.assertIsNot(gemma_quant.apply_srq, before)
        restore()
        self.assertIs(gemma_quant.apply_srq, before)


if __name__ == "__main__":
    unittest.main()
