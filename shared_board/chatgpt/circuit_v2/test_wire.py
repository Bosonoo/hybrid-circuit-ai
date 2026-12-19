import unittest
import torch
import wire_probe as w
import wire_scores


class TestWire(unittest.TestCase):
    def test_selection(self):
        deck=w.pp.subjects()
        rows=[deck[i] for i in w.choose(deck)]
        self.assertEqual({(v["role"],v["length"]) for v in rows},
                         {(k,j) for k in w.pp.world.ROLES for j in (3,7)})
        self.assertEqual(w.earliest("qqq","qqa"),2)
        self.assertEqual(w.earliest("qq","qqa"),2)
        self.assertIsNone(w.earliest("qq","qq"))

    def test_compress(self):
        x=torch.arange(12).view(2,6)
        active=torch.tensor([[0,1,0,0,1,1],[1,0,0,1,0,0]]).bool()
        self.assertEqual(w.pack(x,active).tolist(),[[1,4,5],[6,9,0]])
        self.assertEqual(w.pack(x[:,:,None],active)[:,:,0].tolist(),[[1,4,5],[6,9,0]])

    def test_restored_gate(self):
        import assembly
        import reconnect as rc
        import strobes
        for key,cls in rc.CHOICES.items():
            self.assertIs(assembly.architecture("rehearse_"+key),cls)
        # Sensor current is removed only on the two valid beats. The letter
        # input to a closed-loop policy is produced inside the transition.
        class Pass(torch.nn.Module):
            def forward(self,x,st,text=None,valid=None):
                return x
        class Original:
            def __init__(self,seed):
                self.core=Pass()
        class Fixed(rc.Reconnect,Original):
            pass
        a=Fixed(3)
        self.assertEqual(rc.count(a.core),1)
        eye=torch.ones(2,2,160)
        valid=torch.tensor([[0,1],[1,0]]).bool()
        take=torch.ones((2,2,65))
        self.assertEqual(a.core(eye,None,take,valid).sum().item(),320.)
        self.assertTrue(torch.equal(a.core(eye,None),eye))
        self.assertTrue(torch.equal(a.core(eye,None,text=take,valid=valid),eye*(~valid[...,None])))
        self.assertTrue(torch.equal(eye,torch.ones_like(eye)))
        class Prior(Original):
            def __init__(self,seed):
                super().__init__(seed)
                strobes.isolate(self)
        class Duplicate(rc.Reconnect,Prior):
            pass
        with self.assertRaises(RuntimeError):
            Duplicate(2)

    def test_disagreement(self):
        rows=[dict(wanted="OK",voltage="OK",shown="O",packed="OO",onehot="OK",dark="OK",
                   cold="O",warm="OK",read=True,aligned=True,typed=False,clock=0,
                   confused=0,ticks=2,echo_same=False,echo_prefix=True,nonunit=0,idle_drift=0.,
                   max_input=0.,packed_flips=1,onehot_flips=0,dark_flips=0) for _ in range(12)]
        x=wire_scores.fields(rows)
        self.assertEqual((x["voltage"],x["shown"],x["packed_flips"],x["onehot"]),(12,0,12,12))
