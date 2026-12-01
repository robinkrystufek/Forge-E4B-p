import unittest
import tempfile
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from portable_qat.sparse_rows import MAIN_TABLE, PER_LAYER_PREFIX, SparseSelectedRows


def rows_document(token_id=7, width=8, layer_width=4):
    def entry(table, scale, latent):
        return {"table": table, "token_id": token_id, "original_scale": scale,
                "latent_row": latent, "original_codes": [0] * len(latent),
                "effective_codes": [min(max(round(v / scale), -2), 1) for v in latent]}
    rows = [entry(MAIN_TABLE, 0.1, [0.16, -0.16, 0.04, 0.06, -0.24, 0.14, 0.0, 0.0])]
    rows.extend(entry(f"{PER_LAYER_PREFIX}{i}", 0.05 + i / 1000, [0.16, -0.11, 0.04, 0.06]) for i in range(42))
    return {"schema": "portable-int2-rows-v1", "mapping_sha256": "mapping", "rows": rows}


@unittest.skipIf(torch is None, "PyTorch training extra is not installed in this environment")
class SparseRows(unittest.TestCase):
    def make(self):
        return SparseSelectedRows(rows_document(), token_id=7, mapping_sha256="mapping")

    def test_only_selected_latents_are_trainable_and_scales_are_fixed(self):
        rows = self.make()
        self.assertTrue(all(a is b for a, b in zip(rows.trainable_rows(), rows.parameters())))
        self.assertEqual(sum(p.numel() for p in rows.parameters()), 8 + 42 * 4)
        self.assertAlmostEqual(float(rows._main_scale), 0.1, places=6)
        self.assertEqual(tuple(rows._layer_scales.shape), (42,))

    def test_fixed_grid_forward_and_selected_lookup_gradient(self):
        rows = self.make()
        ids = torch.tensor([[2, 7]])
        base = torch.full((1, 2, 8), 9.0)
        out = rows.replace_input_lookup(ids, base)
        self.assertTrue(torch.equal(out[0, 0], base[0, 0]))
        self.assertTrue(torch.allclose(out[0, 1], torch.tensor([0.1, -0.2, 0.0, 0.1, -0.2, 0.1, 0.0, 0.0])))
        out.sum().backward()
        self.assertIsNotNone(rows.main_latent.grad)
        self.assertGreater(float(rows.main_latent.grad.abs().sum()), 0)
        self.assertIsNone(rows.layer_latent.grad)

    def test_per_layer_lookup_and_tied_head_share_selected_main_row(self):
        rows = self.make()
        ids = torch.tensor([7, 8])
        base = torch.full((2, 4), 5.0)
        per_layer = rows.replace_per_layer_lookup(0, ids, base)
        self.assertTrue(torch.equal(per_layer[1], base[1]))
        self.assertTrue(torch.allclose(per_layer[0], torch.tensor([0.05, -0.1, 0.05, 0.05])))
        hidden = torch.ones((1, 8))
        logits = torch.full((1, 16), -1.0)
        result = rows.replace_tied_head_logit(hidden, logits)
        self.assertEqual(float(result[0, 7].detach()), float(rows.main_row().sum().detach()))
        self.assertEqual(float(result[0, 6].detach()), -1.0)
        (per_layer[0].sum() + result[0, 7]).backward()
        self.assertGreater(float(rows.main_latent.grad.abs().sum()), 0)
        self.assertGreater(float(rows.layer_latent.grad.abs().sum()), 0)

    def test_bfloat16_lookup_preserves_gemma_scale_multiply_order(self):
        rows=self.make()
        token_ids=torch.tensor([[2,7]])
        main=torch.zeros((1,2,8),dtype=torch.bfloat16)
        result=rows.replace_input_lookup(token_ids,main,scalar_embed_scale=1.0)
        expected=(torch.clamp(torch.round(rows.main_latent.detach()/rows._main_scale),-2,1).to(torch.bfloat16)
                  * rows._main_scale.to(torch.bfloat16))
        self.assertEqual(result.dtype,main.dtype)
        self.assertTrue(torch.equal(result[0,1],expected))
        self.assertTrue(torch.equal(result[0,0],main[0,0]))
        ple=torch.zeros((1,2,42*4),dtype=torch.bfloat16)
        ple_result=rows.replace_all_per_layer_lookup(token_ids,ple,scalar_embed_scale=1.0)
        codes=torch.clamp(torch.round(rows.layer_latent.detach()/rows._layer_scales[:,None]),-2,1).to(torch.bfloat16)
        expected_ple=(codes*rows._layer_scales.to(torch.bfloat16)[:,None]).reshape(-1)
        self.assertEqual(ple_result.dtype,ple.dtype)
        self.assertTrue(torch.equal(ple_result[0,1],expected_ple))
        self.assertTrue(torch.equal(ple_result[0,0],ple[0,0]))

    def test_rejects_incomplete_or_wrong_mapping_artifact(self):
        doc = rows_document()
        with self.assertRaisesRegex(ValueError, "mapping identity"):
            SparseSelectedRows(doc, token_id=7, mapping_sha256="other")
        with self.assertRaisesRegex(ValueError, "42 per-layer"):
            SparseSelectedRows({**doc, "rows": doc["rows"][:-1]}, token_id=7)
        broken = rows_document()
        broken["rows"][0]["effective_codes"][0] = -1
        with self.assertRaisesRegex(ValueError, "projected codes"):
            SparseSelectedRows(broken, token_id=7)

    def test_effective_code_export_preserves_fixed_scales_and_exact_codes(self):
        from safetensors.torch import load_file
        from portable_qat.gemma4_sparse import export_effective_selected_rows
        import hashlib

        rows = self.make()
        rows.main_latent.data.add_(0.03)
        rows.layer_latent.data.sub_(0.01)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "checkpoint"
            manifest = export_effective_selected_rows(rows, output, source_model_sha256="source")
            tensors = load_file(str(output / "effective_selected_rows.safetensors"))
            expected_main = torch.clamp(torch.round(rows.main_latent / rows._main_scale), -2, 1).to(torch.int8)
            expected_layers = torch.clamp(torch.round(rows.layer_latent / rows._layer_scales[:, None]), -2, 1).to(torch.int8)
            self.assertTrue(torch.equal(tensors["main_codes"], expected_main))
            self.assertTrue(torch.equal(tensors["per_layer_codes"], expected_layers))
            self.assertTrue(torch.equal(tensors["main_scale"], rows._main_scale.detach().reshape(1)))
            self.assertTrue(torch.equal(tensors["per_layer_scales"], rows._layer_scales.detach()))
            self.assertFalse(manifest["fixed_scales_changed"])
            self.assertEqual(manifest["source_model_sha256"], "source")
            self.assertEqual(manifest["tensor_file_sha256"], hashlib.sha256((output / "effective_selected_rows.safetensors").read_bytes()).hexdigest())

    def test_chunked_loss_normalizes_each_example_before_batch_mean(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from portable_qat.gemma4_sparse import chunked_completion_loss

        class FakeRows:
            token_id=4
            main_latent=torch.zeros(2)
            _main_scale=torch.tensor(0.1)
            @staticmethod
            def _fake_quant_dtype(latent, scales, dtype):
                return latent.to(dtype)

        class FakeHead:
            num_bits=2
            in_features=2
            out_features=5
            weight=torch.zeros((5, 1), dtype=torch.uint8)
            weight_scale=torch.ones((5, 1))
            input_activation_scale=None
            output_activation_scale=None
            bias=None

        class FakeModel:
            model=None
            config=SimpleNamespace(get_text_config=lambda:SimpleNamespace(final_logit_softcapping=None))

        class Trunk:
            def __call__(self, input_ids, attention_mask=None, use_cache=False):
                table=torch.tensor([[0.1,0.2],[0.2,0.1],[0.7,-0.4],[-0.3,0.9],[0.5,0.3]])
                return SimpleNamespace(last_hidden_state=table[input_ids])

        class Binding:
            output=FakeHead()
            rows=FakeRows()

        model=FakeModel(); model.model=Trunk(); binding=Binding()
        def unpack(packed,width):
            raw=packed.to(torch.int16)
            values=[]
            for shift in (0,2,4,6):
                code=(raw >> shift) & 3
                values.append(torch.where(code>=2,code-4,code))
            return torch.stack(values,-1).reshape(*raw.shape[:-1],-1)[...,:width].to(torch.int8)
        fake=SimpleNamespace(_unpack_int2=unpack,_unpack_int4=unpack,apply_srq=lambda x,scale:x)
        ids=torch.tensor([[0,1,2,3],[1,2,3,4]])
        labels=torch.tensor([[-100,-100,1,-100],[-100,2,3,4]])
        mask=torch.ones_like(ids)
        with patch.dict(sys.modules,{"transformers.integrations.gemma_quant":fake}):
            batch=chunked_completion_loss(model,binding,ids,labels,attention_mask=mask,vocab_chunk_size=2)
            first=chunked_completion_loss(model,binding,ids[:1],labels[:1],attention_mask=mask[:1],vocab_chunk_size=2)
            second=chunked_completion_loss(model,binding,ids[1:],labels[1:],attention_mask=mask[1:],vocab_chunk_size=2)
        self.assertTrue(torch.allclose(batch,(first+second)/2,atol=1e-6,rtol=1e-6))

    def test_chunked_loss_can_isolate_selected_output_row_gradient(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from portable_qat.gemma4_sparse import chunked_completion_loss

        class FakeRows:
            token_id = 2
            main_latent = torch.nn.Parameter(torch.tensor([0.5, -0.25]))
            _main_scale = torch.tensor(0.1)

            @staticmethod
            def _fake_quant_dtype(latent, scales, dtype):
                return latent.to(dtype)

        class FakeHead:
            num_bits = 2
            in_features = 2
            out_features = 3
            weight = torch.zeros((3, 1), dtype=torch.uint8)
            weight_scale = torch.ones((3, 1))
            input_activation_scale = None
            output_activation_scale = None
            bias = None

        class Trunk:
            def __call__(self, input_ids, attention_mask=None, use_cache=False):
                table = torch.tensor([[0.2, 0.1], [0.8, -0.4]])
                return SimpleNamespace(last_hidden_state=table[input_ids])

        class Binding:
            output = FakeHead()
            rows = FakeRows()

        model = SimpleNamespace(
            model=Trunk(),
            config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(final_logit_softcapping=None)))

        def unpack(packed, width):
            raw = packed.to(torch.int16)
            values = []
            for shift in (0, 2, 4, 6):
                code = (raw >> shift) & 3
                values.append(torch.where(code >= 2, code - 4, code))
            return torch.stack(values, -1).reshape(*raw.shape[:-1], -1)[..., :width].to(torch.int8)

        fake = SimpleNamespace(_unpack_int2=unpack, _unpack_int4=unpack,
                               apply_srq=lambda x, scale: x)
        ids = torch.tensor([[0, 1]])
        labels = torch.tensor([[-100, 2]])
        with patch.dict(sys.modules, {"transformers.integrations.gemma_quant": fake}):
            trainable = chunked_completion_loss(model, Binding(), ids, labels,
                                               vocab_chunk_size=2, include_selected_head=True)
            trainable.backward()
            self.assertIsNotNone(Binding.rows.main_latent.grad)
            self.assertGreater(float(Binding.rows.main_latent.grad.abs().sum()), 0)
            Binding.rows.main_latent.grad = None
            frozen = chunked_completion_loss(model, Binding(), ids, labels,
                                             vocab_chunk_size=2, include_selected_head=False)
            self.assertFalse(frozen.requires_grad)
            self.assertIsNone(Binding.rows.main_latent.grad)


if __name__ == "__main__":
    unittest.main()
