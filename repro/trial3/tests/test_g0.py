import tempfile
import unittest
from pathlib import Path
import numpy as np
from portable_qat.token_rows import pack, unpack, initialize, row_offset, PACKINGS
from portable_qat.embedding_export import file_hash, manifest_hash, patch_graphs
from portable_qat.embedding_provenance import verify_preserved_vocab_constant
from portable_qat.tokenizer import require_reserved, completion_contract, unchanged_diagnostic

class G0(unittest.TestCase):
    def test_packing(self):
        for kind, byte in zip(PACKINGS, (0xe4, 0x4e)):
            q=[-2,-1,0,1]
            self.assertEqual(pack(q,4,kind),bytes([byte]))
            np.testing.assert_array_equal(unpack(bytes([byte]),4,kind),q)
        for v in range(256):
            for kind in PACKINGS:
                self.assertEqual(pack(unpack(bytes([v]),4,kind),4,kind),bytes([v]))
    def test_invalid(self):
        for codes,width,kind in [([0.0]*4,4,PACKINGS[0]),([2]*4,4,PACKINGS[0]),([0]*3,3,PACKINGS[1]),([0]*4,4,"unknown")]:
            with self.assertRaises(ValueError):
                pack(codes,width,kind)
        with self.assertRaises(ValueError):
            row_offset(4,2,4,2)
    def test_initialization(self):
        r=initialize([0]*4,[[-2,-1,0,1],[-2,-1,0,1]],[2,2],1)
        self.assertEqual(r["effective_codes"],[-2,-2,0,1])
        self.assertEqual(r["clipped_count"],2)
        self.assertEqual(r["latent_row"],[-4,-2,0,2])
        self.assertEqual(initialize([0]*4,[[1,0,-1,-2]],[.5],1)["effective_codes"],[0,0,0,-1])
    def test_slot(self):
        self.assertEqual(require_reserved({"a":0,"<unused100>":7},"<unused100>"),7)
        with self.assertRaises(ValueError):
            require_reserved({"a":7,"<unused100>":7},"<unused100>")
    def test_completion_contract(self):
        class Fake:
            eot_token="<end_of_turn>"
            def get_vocab(self): return {"<end_of_turn>":17,"<unused100>":9}
            def encode(self,text,add_special_tokens=False): return [self.get_vocab()[text]]
            def apply_chat_template(self,messages,*,tokenize,add_generation_prompt,enable_thinking):
                assert tokenize and not enable_thinking
                prefix=[1,9,2,3] if messages[0]["role"]=="system" else [1,2,3]
                return {"input_ids":prefix if add_generation_prompt else prefix+[42,17,5]}
        self.assertEqual(completion_contract(Fake(),"<unused100>",9)["eot_id"],17)
        with self.assertRaises(ValueError):
            completion_contract(Fake(),"<unused100>",17)
    def test_completion_contract_uses_configured_gemma_eot(self):
        class Fake:
            eot_token="<turn|>"
            eos_token="<eos>"
            def get_vocab(self):
                return {"<turn|>":106,"<eos>":1,"<unused100>":256012}
            def encode(self,text,add_special_tokens=False):
                return [self.get_vocab()[text]]
            def apply_chat_template(self,messages,*,tokenize,add_generation_prompt,enable_thinking):
                assert tokenize and not enable_thinking
                prefix=[2,105,106,256012,107] if messages[0]["role"]=="system" else [2,105,106,107]
                return {"input_ids":prefix if add_generation_prompt else prefix+[42,106,107]}
        result=completion_contract(Fake(),"<unused100>",256012)
        self.assertEqual(result["eot_token"],"<turn|>")
        self.assertEqual(result["eot_id"],106)
    def test_unrelated_token_scan_caches_vocab(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        class Processor:
            def __init__(self,**kwargs): pass
            def get_piece_size(self): return 20
            def id_to_piece(self,i): return {8:"<unused1>",9:"<unused2>"}.get(i,"other")
            def encode(self,text,out_type=int): return [{"<unused1>":[8],"<unused2>":[9]}.get(text,[0])][0]
        class Tokenizer:
            all_special_ids=[]
            def __init__(self): self.vocab_calls=0
            def get_vocab(self):
                self.vocab_calls+=1
                return {"<unused100>":18,"<unused1>":8,"<unused2>":9}
            def encode(self,text,add_special_tokens=False): return {"<unused1>":[8],"<unused2>":[9]}.get(text,[0])
            def apply_chat_template(self,messages,**kwargs): return {"input_ids":[1,8,2]}
        original,registered=Tokenizer(),Tokenizer()
        fake_sp=SimpleNamespace(SentencePieceProcessor=Processor)
        with patch.dict(sys.modules,{"sentencepiece":fake_sp}):
            result=unchanged_diagnostic(original,registered,"original","registered","<unused100>")
        self.assertEqual(result["reserved_token"],"<unused1>")
        self.assertEqual(original.vocab_calls,1)
        self.assertEqual(registered.vocab_calls,1)
    def test_preserved_vocabulary_constants_require_exact_allowlist(self):
        expected={"shape":[262144,256],"tensor_type":17,"buffer_bytes":33554432,
                  "buffer_sha256":"abc","quantized_dimension":0,"scale_count":262144,
                  "scale_sha256":"def","zero_point_count":262144,"zero_points_all_zero":True}
        verify_preserved_vocab_constant(expected,expected,"MTP head")
        changed=dict(expected,buffer_sha256="unexpected")
        with self.assertRaisesRegex(ValueError,"identity/metadata mismatch"):
            verify_preserved_vocab_constant(changed,expected,"MTP head")
    def test_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);src=p/"src";src.mkdir()
            row=pack([-2,-1,0,1],4,PACKINGS[1])
            for name in ("main","embed","layer"):
                (src/name).write_bytes(b"H"+row*3+b"T")
            def copy(g):return dict(graph=g,offset=1,length=3)
            inv=dict(schema="portable-int2-mapping-v1",graphs={g:file_hash(src/g) for g in ("main","embed","layer")},
                     tables={"main":dict(rows=3,width=4,copies=[copy("main"),copy("embed"),copy("main")]),
                             "layer":dict(rows=3,width=4,copies=[copy("layer")])})
            rows=[dict(table=t,token_id=i,original_codes=[-2,-1,0,1],effective_codes=[1,0,-1,-2])
                  for t in inv["tables"] for i in (0,2)]
            def m(rows):return dict(schema="portable-int2-rows-v1",mapping_sha256=manifest_hash(inv),rows=rows)
            patch_graphs(src,p/"noop",inv,m([]))
            for g in inv["graphs"]:
                self.assertEqual((src/g).read_bytes(),(p/"noop"/g).read_bytes())
            patch_graphs(src,p/"patch",inv,m(rows))
            changed=pack([1,0,-1,-2],4,PACKINGS[1])
            for g in inv["graphs"]:
                self.assertEqual((p/"patch"/g).read_bytes(),b"H"+changed+row+changed+b"T")
            with self.assertRaises(ValueError):
                patch_graphs(src,p/"bad",inv,m(rows[:-1]))
            self.assertFalse((p/"bad").exists())
            (src/"main").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                patch_graphs(src,p/"identity",inv,m(rows))

if __name__=="__main__":
    unittest.main()
