import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import CONFIG,CODES,write_once
from evaluate import route_metrics,validate_dev
from prepare_data import encode

class ShowcaseTests(unittest.TestCase):
    def test_selection(self):
        from collections import Counter
        self.assertEqual(Counter(x["p"] for x in CONFIG["selected"]),{"train":6,"val":60})
        self.assertEqual(len(CONFIG["training_panel_ids"]),6)
        self.assertEqual(set(CONFIG["training_panel_ids"]),set(CODES))
        self.assertEqual(len({x["request_sha256"] for x in CONFIG["selected"]}),66)

    def test_route_metrics(self):
        self.assertTrue(route_metrics('{"route":"M42"}','{"route":"M42"}')["exact_route"])
        self.assertFalse(route_metrics('{"route":"X"}','{"route":"M42"}')["known_code"])
        self.assertFalse(route_metrics('{"route":"M42","extra":1}','{"route":"M42"}')["schema_correct"])
        self.assertFalse(route_metrics('invalid','{"route":"M42"}')["json_initiated"])

    def test_completion_mask(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                return [1,256012,2] if kwargs["add_generation_prompt"] else [1,256012,2,3,4,5,6,7,8,9,106,10]
            def convert_ids_to_tokens(self,token):
                return str(token)
        r=encode({"id":"p-routing","pair_id":"p","intent":"alarm","_control_id":256012,
            "messages":[{"role":"system","content":"<unused100>"},{"role":"user","content":"request"},
                        {"role":"assistant","content":'{"route":"M42"}'}]},Tokenizer(),106)
        self.assertEqual([t["label"] for t in r["tokens"]],[-100,-100,-100,3,4,5,6,7,8,9,106,-100])
        self.assertEqual(r["control_id_count_in_prefix"],1)
        self.assertEqual(r["supervised_token_count"],8)

    def test_immutable_write(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"a.json"
            write_once(path,{"a":1}); write_once(path,{"a":1})
            with self.assertRaises(ValueError): write_once(path,{"a":2})
            self.assertEqual(json.loads(path.read_text()),{"a":1})

    def test_invalid_dev(self):
        with self.assertRaises(ValueError): validate_dev([])

if __name__=="__main__":
    unittest.main()
