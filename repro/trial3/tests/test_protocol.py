import hashlib
import json
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import CONFIG,CODES,write_once,filehash
from protocol import selection,validate_records,authorize_test,HISTORICAL_PACKAGES,HERE,TRAIN_DEV_SHA,TEST_SHA,frozen_text_hash
from prepare_data import materialize
from evaluate import read_journal,aggregate

class ProtocolTests(unittest.TestCase):
    def test_frozen_inventory(self):
        self.assertEqual(frozen_text_hash(HERE/"selection.json"),TRAIN_DEV_SHA)
        self.assertEqual(frozen_text_hash(HERE/"final_test_selection.json"),TEST_SHA)
        train,dev,test=(selection(x) for x in ("train","dev","test"))
        self.assertEqual([len(train),len(dev),len(test)],[6,60,180])
        self.assertEqual(len({x["request_sha256"] for x in train+dev+test}),246)
        self.assertEqual({x["i"] for x in test}&{2,4,6,7,9,18,728,1769},
                         {2,4,6,7,9,18,728,1769})
        self.assertEqual({x["c"]:f"clinc150-train-{x['i']:05d}-routing" for x in train},
                         CONFIG["training_panel_ids"])
    def test_train_dev_does_not_access_test_selection(self):
        # A complete successful synthetic materialization must not access test.
        from protocol import validate_records as validate
        fake={"train":[],"val":[]}
        selected={}
        for split,part,n in (("train","train",1),("dev","val",10)):
            selected[split]=[]
            for intent in CODES:
                for i in range(n):
                    user=f"{split}-{intent}-{i}"
                    index=len(fake[part]); fake[part].append([user,intent])
                    selected[split].append({"p":part,"i":index,"c":intent,
                        "request_sha256":hashlib.sha256(user.encode()).hexdigest()})
        def guarded(split):
            if split=="test": raise AssertionError("test accessed during train/dev materialization")
            return selected[split]
        panel={x["c"]:f"clinc150-train-{x['i']:05d}-routing" for x in selected["train"]}
        with patch("prepare_data.selection",side_effect=guarded),patch("protocol.selection",side_effect=guarded),patch("prepare_data.filehash",return_value=CONFIG["source_sha256"]),patch("prepare_data.read_json",return_value=fake),patch.dict(CONFIG,{"training_panel_ids":panel}):
            result=materialize(Path("unused"))
        self.assertEqual(set(result),{"train","dev"})
        self.assertEqual([len(result["train"]),len(result["dev"])],[6,60])
        with self.assertRaises(ValueError): validate_records([], "test")
    def test_source_hash_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"source.json"; p.write_text("{}")
            with self.assertRaisesRegex(ValueError,"source bytes"): materialize(p)
    def test_authorization(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"approval.json"
            with self.assertRaises(ValueError): authorize_test(None)
            p.write_text(json.dumps({"authorized":True,"scope":"historical-final-test-360",
                 "packages":HISTORICAL_PACKAGES,"selection_sha256":filehash(HERE/"final_test_selection.json"),
                 "approval_reference":"synthetic test only"}))
            self.assertEqual(authorize_test(p),filehash(p))
            p.write_text("{}")
            with self.assertRaises(ValueError): authorize_test(p)
    def test_reproduced_test_scope(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"approval.json"
            own={"zero_update":"a"*64,"update_025":"b"*64}
            record={"authorized":True,"scope":"reproduced-final-test-360",
                    "packages":own,"control_sha256":"c"*64,
                    "selection_sha256":filehash(HERE/"final_test_selection.json"),
                    "approval_reference":"synthetic fixture"}
            p.write_text(json.dumps(record))
            self.assertEqual(authorize_test(p,test_kind="reproduced",packages=own,control_sha256="c"*64),filehash(p))
            for kind,kwargs in (("historical",{}),("reproduced",{"packages":HISTORICAL_PACKAGES}),("reproduced",{"control_sha256":"d"*64})):
                with self.assertRaises(ValueError): authorize_test(p,test_kind=kind,**kwargs)
            record["packages"]=dict(HISTORICAL_PACKAGES)
            p.write_text(json.dumps(record))
            with self.assertRaises(ValueError): authorize_test(p,test_kind="reproduced")
    def test_journal_resume_aggregate_and_ambiguous_interruption(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"responses.jsonl"
            ident={"packages":{"zero":"z","trained":"t"},"split":"dev"}
            expected={"a":{},"b":{}}
            self.assertEqual(read_journal(p,ident,expected),{})
            row={"package":"zero","package_sha256":"z","id":"a","response":"bad"}
            p.write_text(json.dumps(row)+"\n",encoding="utf-8")
            marker=p.with_suffix(p.suffix+".pending.json")
            write_once(marker,{"package":"zero","package_sha256":"z","id":"a"})
            observed=read_journal(p,ident,expected)
            self.assertFalse(marker.exists())
            self.assertEqual(observed,{("zero","a"):"bad"})
            write_once(marker,{"package":"zero","package_sha256":"z","id":"b"})
            with self.assertRaisesRegex(ValueError,"ambiguous"): read_journal(p,ident,expected)
            self.assertTrue(marker.exists())
            marker.unlink()
            records=[{"id":"a","intent":"alarm","messages":[{},{},{"content":'{"route":"M42"}'}]},
                     {"id":"b","intent":"weather","messages":[{},{},{"content":'{"route":"K17"}'}]}]
            observed.update({("zero","b"):'{"route":"M42"}',("trained","a"):'{"route":"M42"}',
                             ("trained","b"):'{"route":"X"}'})
            result=aggregate(records,observed,["zero","trained"])
            self.assertEqual(result["trained"]["counts"]["exact_route_accuracy"],0.5)
            self.assertEqual(result["trained"]["counts"]["known_code_rate"],0.5)
            self.assertEqual(result["zero"]["confusion_matrix"]["weather"],{"M42":1})
            self.assertEqual(result["trained"]["confusion_matrix"]["weather"],{"<invalid_or_nonjson>":1})
            with self.assertRaises(ValueError): read_journal(p,dict(ident,split="test"),expected)
            with p.open("a",encoding="utf-8") as stream: stream.write("{")
            with self.assertRaisesRegex(ValueError,"incomplete"): read_journal(p,ident,expected)
    def test_duplicate_journal_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"responses.jsonl"; ident={"packages":{"zero":"z"}}
            read_journal(p,ident,{"a":{}})
            line=json.dumps({"package":"zero","package_sha256":"z","id":"a","response":"x"})+"\n"
            p.write_text(line*2)
            with self.assertRaises(ValueError): read_journal(p,ident,{"a":{}})

if __name__=="__main__": unittest.main()
