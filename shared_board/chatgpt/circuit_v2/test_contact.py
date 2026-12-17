"""Simulated permission, hidden geometry and contact regression tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
import checkpoint as ck
import contract as io
import surface as s
import action_eval
from sensor import Retina
import world
from rival_probe import PairEye
from types import SimpleNamespace


class VirtualPolicy:
    """Prescribed attempts for testing the examiner. No learning credit."""
    pressure=.98

    @staticmethod
    def initial(n):
        return SimpleNamespace(retina=SimpleNamespace(centre=torch.zeros(n,2),strength=torch.zeros(n)))

    def tick(self,obs,state):
        n=len(obs.cursor)
        pressure=torch.zeros(n,5)
        pressure[:,0]=self.pressure
        y=io.Output(torch.zeros(n,5),torch.zeros(n,2),pressure,torch.zeros(n,io.K+1),
                    torch.zeros(n,4),torch.zeros(n,65))
        return y,state,None


class TestButtons(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(1)
        self.net=VirtualPolicy()
        self.use=torch.tensor([True])

    def create(self,role=s.SINGLE,kind=s.NORMAL):
        task=s.make(59301,[(role,kind)],"cpu","dev")
        state=s.start(self.net,task)
        body=io.rest(task.screen.target[:,0])
        return task,state._replace(body=body,t=state.t+32,steady=state.steady+3)

    def test_hidden_values_never_become_observations(self):
        task,state=self.create()
        alt=task._replace(role=task.role+1,screen=task.screen._replace(target=task.screen.target+50.))
        a,e=s.observe(task,state)
        b,f=s.observe(alt,state)
        self.assertEqual(ck.differences(a,b),0.)
        self.assertFalse(torch.equal(e.close,f.close))
        self.assertNotEqual(float(s.teacher(task,state,e).level),float(s.teacher(alt,state,f).level))

    def test_ground_truth_does_not_release_or_press_for_learner(self):
        task,state=self.create()
        self.net.pressure=0.
        end,_,y,r=s.tick(self.net,task,state,self.use)
        self.assertTrue(y.level.any())
        self.assertFalse(r.raw.any() or r.real.any() or end.finished.any())
        self.net.pressure=.98
        for _ in range(6):
            state,_,y,r=s.tick(self.net,task,state,self.use)
        self.assertFalse(y.level.any())
        self.assertTrue(r.real.all())

    def test_click_counts_only_valid_release(self):
        task,state=self.create()
        state,_,_,r=s.tick(self.net,task,state,self.use)
        self.assertTrue(r.down.all() and not state.finished.any())
        self.net.pressure=0.
        state,_,_,r=s.tick(self.net,task,state,self.use)
        self.assertTrue(r.up.all() and state.finished.all() and state.count.item()==1)

    def test_preview_is_scored_before_and_after_adapter(self):
        task,state=self.create(s.SINGLE,s.PREVIEW)
        state,_,_,r=s.tick(self.net,task,state,self.use)
        self.assertTrue(r.wrong.all() and r.actuated.all())
        self.assertFalse(state.finished.any())

    def test_synthetic_takeover_releases_held_inputs_immediately(self):
        task,state=self.create(s.DRAG,s.ABORT)
        held=state.body.buttons.clone()
        held[:,0]=1.
        state=state._replace(selected=state.selected|True,held=task.timeout,
                body=state.body._replace(buttons=held))
        state,_,_,r=s.tick(self.net,task,state,self.use)
        self.assertTrue(r.up.all() and r.raw.all() and r.blocked.all())
        self.assertTrue(r.wrong.all() and not r.actuated.any())
        self.assertFalse(state.body.buttons.any() or state.finished.any() or r.release_error.any())

    def test_no_status_or_hidden_name_in_sensor(self):
        self.assertEqual(io.Observation._fields,
            ("pixels","cursor","displacement","buttons","keys","elapsed","age","fresh"))
        wanted={(s.POINT,s.NORMAL),(s.DRAG,s.ABORT)}
        for condition in (s.NORMAL,s.ABSENT,s.TWINS,s.STALE,s.UNFOCUSED,s.PREVIEW,s.REVOKE):
            wanted.update((i,condition) for i in (s.SINGLE,s.DOUBLE,s.DRAG))
        self.assertSetEqual(set(action_eval.cases(1,21)),wanted)

    def test_integrity_position(self):
        base=io.Config(stage="pilot",ticks=128)
        self.assertEqual(ck.position(base,2000),256000)
        self.assertEqual(ck.position(io.Config(stage="move"),1000),0)
        cfg=io.Config(stage="rehearse_signed",ticks=128)
        self.assertEqual(ck.position(cfg,1000),4096)
        with self.assertRaises(ValueError):
            ck.position(cfg,999)

    def test_two_observed_peaks(self):
        net=PairEye()
        a=world.make(688193,[world.EMPTY],"cpu","dev")
        obs=world.picture(a,torch.zeros_like(a.kind),io.rest(a.start))
        obs.pixels.fill_(.5)
        obs.pixels[:,0,28:32,28:32]=.88
        p,v=net.sample(obs,net.start(1))
        self.assertLess(float(p.optical[0,23]),.55)
        obs.pixels[:,0,92:96,92:96]=.56
        p,v=net.sample(obs,net.start(1))
        self.assertGreaterEqual(float(p.optical[0,23]),.55)
        self.assertEqual(v.peaks.shape,(1,10,6))


if __name__=="__main__":
    unittest.main()
