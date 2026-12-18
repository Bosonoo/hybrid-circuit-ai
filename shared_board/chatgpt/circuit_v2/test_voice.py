"""Unit checks with artificial charges. No test name is fitted."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from fit_voice import Phase,chunks,spelling
from voice import VoiceCore,WIDTH,VOCAB,GATES


class TestVoice(unittest.TestCase):
    def test_teacher_edges(self):
        import release
        sequences=[("A.","Okay, Lua."),("B.","Okay, Kan.")]
        packets=list(chunks(sequences,3))
        dw=release.legacy().dw
        for i,expected in enumerate(("Lua","Kan")):
            parts=torch.cat([p[0][i] for p in packets]).tolist()
            self.assertEqual(parts,dw.encode("Q: "+sequences[i][0]+"\nA: "+sequences[i][1]+"\n").tolist())
            labels=[int(p[2][i]) for p in packets if p[1] is not None]
            self.assertEqual(dw.decode(labels),expected)
            self.assertEqual([p[1] for p in packets if p[1] is not None],[0,1,2])

    def test_phase_labels_never_reach_policy(self):
        g=torch.Generator().manual_seed(111)
        n=20
        x=torch.randn(n,2,GATES,generator=g)*.001
        phase=Phase()
        phase.learn(x,None)
        for i in range(3):
            v=x.clone()
            v[:,-1,i]+=1.
            phase.learn(v,i)
        w,b,penalty=phase.solve()
        self.assertGreater(penalty,0)
        self.assertEqual(phase.samples,[5*n,3*n])
        self.assertLess(float(b.abs().max()),.1)
        v=F.linear(torch.eye(3,GATES),w,b)
        self.assertTrue(torch.allclose(v,torch.eye(3),atol=.01))

    def test_only_live_contacts(self):
        current=F.one_hot(torch.tensor([2,3]),VOCAB).float()
        state=torch.zeros(2,WIDTH)
        touched=SimpleNamespace(eligible=lambda z:torch.tensor([[.4,.6,.2],[.6,.4,.3]]),
            projection=torch.zeros(3,8,6),offset=torch.zeros(3,8),
            ports=torch.arange(24).view(3,8))
        touched.projection[1,5,1]=.9
        pulse,gate,_=VoiceCore.drive(touched,state,state,current,torch.ones(2,6),
                                    torch.tensor([True,False]))
        self.assertEqual(gate.flatten().tolist(),[1.,0.])
        self.assertEqual(int(pulse[0].argmax()),13)
        self.assertEqual(float(pulse[0].sum()),1.)

    def test_centred(self):
        x=torch.eye(8).repeat(4,1)+.2
        y=torch.arange(8).repeat(4)+22
        w,b,ports,score=spelling(x,y)
        self.assertEqual(score["exact"],len(x))
        z=F.linear(x,w,b).argmax(1)
        self.assertTrue(torch.equal(ports[z],y))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
