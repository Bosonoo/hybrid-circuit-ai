"""Artificial currents for exercising the simulator. No exam or fitted state."""
from pathlib import Path
import os
import sys
import unittest
from tempfile import TemporaryDirectory
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from notepad_run import (perform,segment,episode,files,read,restore_state,
                         MODELS,replay_scene,trace,fingerprint,QUIET)
from notepad_course import assemble_model,codes
from notepad_cases import panel

ROOT=Path(os.environ["CIRCUIT_V2_HOME"])


def current(actor,choice,content):
    r=actor.net.region
    r.route.weight.zero_()
    r.route.bias.zero_()
    r.route.bias[choice]=25
    r.speak.weight.zero_()
    r.speak.bias.fill_(25)
    r.none.weight.zero_()
    r.none.bias.fill_(50)
    r.null.zero_()
    pieces=list(actor.port.encode(codes(content)))+[3]
    r.null[0,:len(pieces)*16]=r.alphabet[pieces].flatten()*5


class Simulated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor,cls.keys,_=assemble_model(ROOT,MODELS[1],1)
        cls.cases=panel("train")[:2]

    @torch.inference_mode()
    def test_wait(self):
        current(self.actor,2,"green")
        with TemporaryDirectory(dir=ROOT) as d:
            out=Path(d)
            cfg=dict(arm="test",seed=1,lesson="own")
            episode(out,cfg,"fixture",self.cases,0,self.actor,self.keys)
            q,r,w=files(out,0)
            for i,row in enumerate(read(q)["steps"]):
                assert len(row)==12 and all(v["presses"]==0 and v["quiet"]==QUIET for v in row.values())
                snap=restore_state(out/("state%02d.pt"%i))
                assert row["edit"]["review"]==fingerprint(snap[0])==row["check"]["before"]
                assert row["own"]["visible"]==row["blank"]["visible"]==row["other"]["visible"]
                assert row["write"]["submitted"]==0 and not row["plain"]["complete"]
            assert all(not x for x in read(r).values())

    @torch.inference_mode()
    def test_write(self):
        a=self.actor
        current(a,0,"green")
        case=self.cases[0]
        carry,doc,reply,tape,row=perform(a,self.keys,case,"write",None,"")
        assert carry is not None and reply==doc=="green" and row["buttons"]==[0],row
        assert row["presses"]>=7 and row["delivery"]["clean"]
        cursor,other=replay_scene(self.keys,case,"write",None,"",tape,row,reply)
        assert cursor==carry[1] and other==doc
        current(a,1,"Next")
        steps={}
        final,still=segment(steps,a,self.keys,case,"check","check",carry,doc)
        v,move,letter=steps["check"]
        assert final and still==doc and letter=="Next" and v["buttons"]==[1],v
        assert v["before"]==row["review"] and trace(move)==v["moved"]

    @torch.inference_mode()
    def test_file(self):
        a=self.actor
        current(a,3,"demo")
        case=self.cases[1]
        # A trained read should switch to Chat. A forced second Files
        # selection must never be counted as a submitted reply.
        for doc,code in [("apple",0),("123",6)]:
            end,paper,msg,motion,row=perform(a,self.keys,case,"read",None,doc)
            assert end is None and paper==doc and not msg and row["view"]==int(not code),row
            assert row["light"] and row["closed"]==code and row["buttons"][0]==2
            replay_scene(self.keys,case,"read",None,doc,motion,row,msg)


if __name__=="__main__":
    unittest.main()
