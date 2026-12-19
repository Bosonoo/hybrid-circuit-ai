from unittest import TestCase
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import copy
import json
import tempfile

import evidence_audit as audit
from crossbar_cases import cases
import crossbar_scores as paths
import document_scores
import marathon_scores


class Evidence(TestCase):
    def test_filter(self):
        self.assertEqual(audit.compact(dict(secret=8,correct="redacted",plan={"n":12},
                                            owner=0,token=7,score=float("nan"))),{"plan.n":12})
        self.assertEqual(audit.compact(dict(arm="control",seed=1,secret=9,
                              config=dict(batch=32,session="redacted")),audit.SETTINGS),
                         dict(arm="control",seed=1,**{"config.batch":32}))
        self.assertEqual(audit.excluded(Path("v2workspaceexample/connection.json")),"rental access or account")
        self.assertEqual(audit.excluded(Path("v2books/shelf01.json")),"text or tokenizer")
        self.assertEqual(audit.key(Path("bad name/filename.json"))[:2],("other","private"))

    def test_jsonl(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            (root/"train.jsonl").write_bytes(b'{"loss":5}\n{"loss":3,"message":"redacted"}\n')
            (root/"bad.json").write_bytes(b'{"score":')
            with patch.object(audit,"DATA",root),patch.object(audit,"ROOT",root.resolve()):
                bad=audit.packet(Path("bad.json"))
                self.assertEqual(bad[0]["state"],"unscored")
                data,_,info=audit.packet(Path("train.jsonl"))
                self.assertEqual(data["lines"],2)
                self.assertEqual(info,{"loss":3})
                self.assertNotIn("redacted",json.dumps(data))

    def test_filenames(self):
        self.assertEqual(audit.family(Path("v2test/settings.json")),"settings")
        self.assertEqual(audit.family(Path("v2packet/settings.json")),"pack")
        self.assertEqual(audit.family(Path("v2workspaceexample/test.json")),"worker")
        self.assertEqual(audit.family(Path("v2books/measure.json")),"books")


class RouteScore(TestCase):
    def sample(self):
        class Mock:
            vocab=[]
            def decode(self,idx):
                return self.vocab[idx[0]]
            def label(self,word):
                self.vocab.append(word)
                return {"n":1,"text":[len(self.vocab)+7],"reason":"end"}
        c=Mock()
        records=[dict(one=c.label(row["target"]),receipt=c.label("OK"),second=c.label(row["reply"]),
                      **{"return":c.label(row["target"])}) for row in cases()]
        proofs=[dict(size=32,hash="a"*64,bytes=41244,max_before=0,max_after=0,changed=0) for _ in range(16)]
        return c,dict(run="stockwide1",mode="full",cases=paths.FROZEN,weights="b"*64,updates=0,
                      device=False,limit=16,seconds=1.,proofs=proofs,results=records)

    def test_paired_criteria(self):
        codec,doc=self.sample()
        def read():
            return paths.measure("stockwide1","full",doc,codec,"b"*64)
        blank=read()
        self.assertEqual(len(blank),12)
        self.assertEqual([row["pair_valid"] for row in blank],[64,32,32]*4)
        doc["results"][0]["one"]=doc["results"][1]["one"]
        doc["results"][0]["second"]=codec.label("unrelated")
        doc["proofs"][0]["changed"]=1
        t=read()[0]
        self.assertEqual((t["pair_first"],t["same_one"],t["pair_last"],t["pair_valid"]),(63,1,64,63))
        self.assertFalse(t["replay"])
        doc["weights"]="other"
        with self.assertRaises(AssertionError):
            read()

    def test_thresholds(self):
        baseline=({"correct":100},set())
        update=({"correct":120},set())
        parent=dict(natural=True,comparable=True,new640=0,new320=0)
        reply=dict(before640=487,after640=475,before320=211,after320=227,new640=0,new320=0,comparable=True)
        self.assertTrue(marathon_scores.judge(1,parent,reply,baseline,update)["passed"])
        for key,value in (("new640",1),("after640",474),("after320",226),("comparable",False)):
            self.assertFalse(marathon_scores.judge(1,parent,{**reply,key:value},baseline,update)["passed"])
        self.assertFalse(marathon_scores.judge(1,parent,reply,baseline,({"correct":119},set()))["passed"])

    def test_no_action_is_stricter_than_chat(self):
        s={k:dict(n=32,complete=32,raw_ticks=0,acknowledged=0)
           for k in ("wait","discuss","other")}
        s["wait"].update(complete=16,acknowledged=16,raw_ticks=180)
        d=document_scores.score_control(s)
        self.assertEqual((d["wait"],d["acknowledged"],d["moves_while_waiting"]),(16,16,180))
