"""The speed voltage must survive speaker, drawing and ordinary device ticks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch

import assembly
import checkpoint as ck
from mature import Mature,RecentSpeed,Live
from local_order import Deliberate
import pause_ui as ui
from test_pending import fixture


class Assemble(unittest.TestCase):
    @torch.no_grad()
    def test_speaker_and_hand_share_one_state(self):
        ck.initialise(1)
        for cls,stage in ((Mature,"rehearse_mature"),(RecentSpeed,"rehearse_recent_speed")):
            self.assertIs(assembly.architecture(stage),cls)
            model=cls(1).eval()
            # No other model held by the controller.
            self.assertEqual(sum(isinstance(q,Deliberate) for q in model.modules()),1)
            s=model.initial(1)
            scene,board=fixture()
            observation=ui.observe(board,scene)
            self.assertIs(type(s),Live)
            self.assertFalse(bool(s.velocity))
            for cut in (False,True,False):
                out,s,_=model.tick(observation._replace(displacement=torch.tensor([[.6,.8]])),s,cut=cut)
                self.assertIs(type(s),Live)
                self.assertAlmostEqual(float(s.velocity),1.)
                self.assertEqual(s.pause.talk.voice.shape,(1,96))
                self.assertEqual(s.arm.features.shape[-1],8)
                self.assertTrue(all(torch.isfinite(x).all() for x in out))

    def test_combination_owns_only_the_current(self):
        smaller=set(Deliberate(1).state_dict())
        for cls in (Mature,RecentSpeed):
            model=cls(1)
            self.assertEqual(set(model.state_dict())-smaller,{"settle"})
            self.assertEqual(model.settle.shape,(2,))


if __name__=="__main__":
    unittest.main()
