"""Port, feedback and isolation tests on a synthetic font and tiny mock."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_cases import condition,grade,histories,mark
from galley_cell import Galley,GlyphPort
from galley_run import Prompt,FROZEN,codes,replay,state_distance
from test_keyway import synthetic


class Tiny:
    """Count observations. Always request one 'a', then end."""
    def __call__(self,ids,state=None):
        total=sum(int(n) for n in ids.ravel())
        last=0 if state is None else int(state[0][0])
        output=torch.zeros((1,1,104))
        output[0,0,8+ord("a")-32 if int(ids[0,-1])==2 else 3]=1.
        return output,((torch.tensor([[total+last]]),),)


def writer():
    bank,w=synthetic()
    g=object.__new__(Galley)
    g.w=w
    g.horizon=48
    g.clock=False
    g.p={"out.weight":np.zeros((3,2))}
    g.net=Tiny()
    g.port=object.__new__(GlyphPort)
    g.port.single=np.arange(8,103)
    g.port.links={}
    g.port.output=[None]*8+[np.array([j],np.int16) for j in range(95)]
    return g,bank


class TestPort(unittest.TestCase):
    def test_split(self):
        self.assertEqual(FROZEN,mark())
        seen=set()
        for i,(group,_,turns) in enumerate(histories()):
            for k,(query,_) in enumerate(turns):
                self.assertLessEqual(len(query),72)
                case=condition(i,k)
                self.assertEqual(group,case["label"])
                self.assertNotIn(case["scene"],seen)
                seen.add(case["scene"])
        self.assertEqual(len(seen),48)

    def test_grade(self):
        self.assertTrue(grade("hold","wait","Wait!")["exact"])
        self.assertTrue(grade("hold","wait","I'll draw")["commitment"])
        self.assertFalse(grade("hold","wait","I'll draw")["exact"])
        self.assertFalse(grade("quote","ok","OK")["exact"])
        self.assertFalse(grade("count","6","6 or 7")["exact"])
        self.assertTrue(grade("count","7","Seven.")["exact"])

    def test_byte_pairs(self):
        g,_=writer()
        port=g.port
        def symbol(ch):
            return int(port.single[ord(ch)-32])
        a,b,d=map(symbol,"abd")
        port.links={(a,b):(2,103),(b,d):(1,104),(103,d):(3,105),(a,symbol("1")):(4,106)}
        self.assertEqual(port.encode(codes("abd ab a1")),[a,104,8,103,8,a,symbol("1")])
        with self.assertRaises(AssertionError):
            port.encode(codes("\t"))

    def test_hidden_text(self):
        actor,bank=writer()
        screen=Prompt(bank,condition(0,0),"New request?")
        other=replay(screen)
        other.wish="unobserved"
        state=actor.birth()
        a=actor.piece(actor.receive(screen.frame(),state))
        b=actor.piece(actor.receive(other.frame(),state))
        np.testing.assert_array_equal(a.prompt,codes("New request?"))
        self.assertEqual(state_distance(a.language,b.language),0)
        self.assertFalse(state.language)
        self.assertEqual(a.pen.expected.tolist(),codes("a").tolist())
        screen.message="New request!"
        screen.changed=True
        updated=actor.receive(screen.frame(),state)
        self.assertGreater(state_distance(a.language,updated.language),0)

    def test_wait_then_error(self):
        actor,bank=writer()
        screen=Prompt(bank,condition(0,1),"Repeat")
        now=actor.piece(actor.receive(screen.frame(),actor.birth()))
        state=now._replace(pen=now.pen._replace(clock=1,phase=2))
        screen.focus=True
        screen.changed=True
        signal,held=actor.act(screen.frame(),state)
        self.assertFalse(signal.any())
        self.assertEqual(held.pen.clock,2)
        self.assertEqual(held.token,state.token)
        self.assertEqual(state_distance(held.language,state.language),0)
        screen.text="z"
        screen.changed=True
        signal,bad=actor.act(screen.frame(),held)
        self.assertFalse(signal.any())
        self.assertEqual(bad.issue,9)
        self.assertEqual(state_distance(bad.language,state.language),0)
        screen.text="a"
        screen.changed=True
        actor.drive=lambda st,*args:(np.zeros(3),st)
        _,good=actor.act(screen.frame(),held)
        self.assertGreater(state_distance(good.language,state.language),0)
        self.assertEqual(good.pen.next_key,96)
        self.assertEqual(good.token,-1)
        self.assertFalse(good.issue)

    def test_bounds_and_pause(self):
        actor,bank=writer()
        screen=Prompt(bank,condition(1,1),"Write")
        now=actor.receive(screen.frame(),actor.birth())
        self.assertEqual(actor.piece(now._replace(pieces=48)).issue,21)
        self.assertEqual(actor.piece(now._replace(token=3)).issue,22)
        self.assertEqual(actor.piece(now._replace(token=7)).issue,23)
        full=now.pen._replace(expected=codes("X"*72))
        self.assertEqual(actor.piece(now._replace(pen=full)).issue,24)
        signal,quiet=actor.act(np.zeros_like(screen.frame()),now)
        self.assertFalse(signal.any())
        self.assertEqual(state_distance(quiet.language,now.language),0)
