"""Contract tests for the user feedback diagnostic."""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from feedback_cases import body,KEYS,classify,ARMS,BRIEF,LONG,inputs,facts
from feedback_run import bundle,restore,state_id,scores,SITES


def guess(text,stop="end"):
    return dict(text=text,reason=stop,ids=[9],blocked=0)


class TestFeedback(unittest.TestCase):
    def test_error(self):
        for v,c in (("Lan",5),("Landor",6),("lnd",8),(" LAND. ",2),("",4),("rain",7)):
            assert classify("Land",guess(v))==c
        assert classify("Land",guess("Land","limit"))==9

    def test_no_answer(self):
        for k in KEYS:
            for arm in ARMS:
                for code in (2,4,5,6,7,8,9):
                    msg=body(k,"Echo","Vale",code,arm)
                    assert ("Echo" in msg)==(arm=="teach")
                    assert ("Vale" in msg)==(arm in ("change","maybe"))
                    assert (not msg)==(arm=="short")
        assert set(ARMS)==set(BRIEF)|set(LONG)|{"short"}

    def test_fields(self):
        fresh={k:[chr(65+j)+k for j in range(12)] for k in KEYS}
        for deck in ("original","fresh"):
            for k in KEYS:
                for d in inputs({"fresh":fresh},deck,k):
                    assert facts(d)[k]==d["expected"]

    def test_credit(self):
        batch=inputs({},"original","name")
        assert len(batch)==12
        entries={k:[guess(facts(d)["job"] if k in ("earlier","neighbour")
                      else d["expected"]) for d in batch] for k in SITES}
        entries["first"][0]=guess("Unrelated")
        entries["neighbour"][1]=guess("Unrelated")
        entries["later"][2]=guess(batch[3]["expected"])
        normal=scores(batch,"name","hint",entries)
        assert [j["complete"] for j in normal[:4]]==[1,0,0,1]
        assert normal[0]["recovered"] and normal[1]["collateral"]
        assert normal[2]["later_opposite"] and normal[2]["later_supplied"]
        assert scores(batch,"name","change",entries)[2]["later"]==1

    def test_restart(self):
        torch.manual_seed(71)
        state=((torch.randn(12,48),torch.zeros(12,32)),(torch.rand(12,6144),torch.zeros(12,1)))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.npz"
            h=bundle(path,state)
            assert h==bundle(path,state)
            restored=restore(path,state)
            assert state_id(restored)==state_id(state)
            restored[1][0][4,5]+=1.
            assert state_id(restored)!=state_id(state)
            with self.assertRaises(AssertionError):
                restore(path,state[:1])


if __name__=="__main__":
    unittest.main()
