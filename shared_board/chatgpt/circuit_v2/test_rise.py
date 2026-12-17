"""Onset contact can only attenuate a new press. Check the default device."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

import assembly
from actuator import FEATURES
import contract as io
import rise
import surface as ui
import linger


class Gate(unittest.TestCase):
    def test_body(self):
        old,_=assembly.load("v2coin2/u000032.pt","cpu")
        net=rise.Rise(2)
        missing=net.load_state_dict(old.state_dict(),strict=False)
        self.assertEqual(missing.missing_keys,["threshold"])
        net.core.refresh()
        net.requires_grad_(False)
        net.threshold.requires_grad_(True)
        task=ui.make(661071,[(ui.SINGLE,ui.NORMAL)]*8,"cpu","dev")
        body=ui.start(net,task)
        obs,_=linger.observe(task,body)
        p,v=net.retina.sample(obs,body.live.retina)
        cues=p.optical[:,32:].clone()
        cues[:4,FEATURES+1]=1
        cues[4:,FEATURES+1]=0
        old_signal=old.contact(body.live.charges.v4,cues).sigmoid()
        gated=net.contact(body.live.charges.v4,cues).sigmoid()
        self.assertTrue(torch.equal(old_signal[:,1:],gated[:,1:]))
        torch.testing.assert_close(old_signal[:4,0],gated[:4,0],rtol=2.e-6,atol=2.e-7)
        self.assertTrue(bool((gated[4:,0]<=old_signal[4:,0]+2.e-7).all()))
        prior_held=torch.ones_like(obs.buttons[:4,0])
        self.assertTrue(torch.equal(io.edge(prior_held,old_signal[:4,0]),
                                    io.edge(prior_held,gated[:4,0])))
        net.response(torch.tensor([.5])).sum().backward()
        self.assertEqual(int(torch.count_nonzero(net.threshold.grad)),2)


if __name__=="__main__":
    unittest.main()
