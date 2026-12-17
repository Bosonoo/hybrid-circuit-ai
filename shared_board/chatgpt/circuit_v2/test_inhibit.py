"""Live and batched charges must agree. The terminal sees no teaching labels."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

import checkpoint as ck
from fit_inhibit import local_patterns,sum_current,peaks
from inhibit import Local,Separate
import paper_window as w
import teach_pairs
import word_world as env
from word_contact import unpack


class Replay(unittest.TestCase):
    @torch.no_grad()
    def test_replay(self):
        source=teach_pairs.prepare("v2phase1/u000250.pt","cpu")
        pad=w.Pad("cpu")
        lines=["Click it.","Do not click it.","Tap it twice.","Don't do that."]
        practice=env.sheet(pad,lines,118007)
        for cls in (Local,Separate):
            net=cls(1)
            net.load_state_dict(source.state_dict())
            net.core.refresh()
            net.eval()
            net.retina.discharge.weight.normal_(0,.65)
            net.retina.discharge.bias.normal_(0,.3)
            pattern,index=local_patterns(net,pad,lines)
            signal=sum_current(pattern,index)
            if cls is Local:
                signal[:,-1:]=peaks(net,pattern,index).sigmoid()
            state=w.initial(net,practice)
            done,tape=w.Loop(net,pad,practice).run(practice,state,env.FRAMES)
            self.assertEqual([r["heard"] for r in teach_pairs.printed(pad,tape)],lines)
            trace=unpack(done.live.retina)[0]
            self.assertLess(float((trace-signal).abs().max()),1e-5)
            self.assertEqual(ck.differences(done.live.charges.links,state.live.charges.links),0.)
            self.assertEqual(trace.shape[1],1024)
            self.assertEqual(net.retina.evidence(trace).shape,(4,4))


if __name__=="__main__":
    unittest.main()
