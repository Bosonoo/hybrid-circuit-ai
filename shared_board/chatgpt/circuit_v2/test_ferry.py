"""Private-asset-free harness tests. The synthetic arrays confer no earned score."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import inspect
import numpy as np
import torch

from keyway_cell import normal,locate
from ferry_cases import audit,SCENES,take,task,layout,names
from ferry_cell import heading,move,start,spelling,match
from ferry_world import Booth
from ferry_run import LOCK
from dovetail_cell import LineState


def paper():
    x=np.zeros((95,16,8),np.uint8)
    x.reshape(95,-1)[np.arange(1,95),np.arange(1,95)]=255
    b=np.stack([x,x])
    w=np.tile(normal(x).T,(1,2))
    return b,w


class PenTest:
    def __init__(self,eye):
        self.w=eye
    def initial(self):
        return SimpleNamespace()
    def drive(self,pen,goal,pos,down):
        d=goal-pos
        d=d*min(1.,6./max(.1,float(np.linalg.norm(d))))
        return np.array([*d,float(not down and np.linalg.norm(goal-pos)<=2.)],np.float32),pen


def preset(action,word):
    group=torch.zeros(1,5)
    group[0,action]=15.
    spell=torch.zeros(1,7,27)
    spell[:,:,26]=1.
    for j,c in enumerate(word):
        spell[0,j,ord(c)-97]=5.
    return group,spell,LineState((),torch.zeros(1,32,192))


class Ferry(unittest.TestCase):
    def test_hash(self):
        proof=audit()
        self.assertEqual(proof["deck"],LOCK)
        self.assertEqual(proof["total"],956)
        self.assertEqual(len(take("plain")),72)
        for panel in SCENES[:4]:
            for k in (3,4):
                for lag in (0,16):
                    self.assertEqual(sum(task(panel,j)["task"]==k and
                        layout(panel,j,"normal")["case"]["delay"]==lag
                        for j in take(panel)),18)

    def test_binding(self):
        bank,w=paper()
        j=next(j for j in take("plain") if task("plain",j)["task"]==4)
        row=task("plain",j)
        codes=np.array([ord(c)-97 for c in row["answer"]]+[26]*7)[:7]
        self.assertIsNone(spelling(np.zeros(7,int)))
        self.assertIsNone(spelling(np.full(7,26,int)))
        q=[]
        centers=[]
        for v in ("normal","rotate","twice","missing","shift","cancel"):
            desk=Booth(bank,"plain",j,v)
            desk.announce(row["texts"][-1],True)
            q.append(desk.frame())
            self.assertIsNone(heading(w,q[-1]))
            desk.step(np.zeros(3))
            words,points=heading(w,desk.frame())
            index=match(words,4,codes)
            if v in ("twice","missing"):
                self.assertIsNone(index)
            else:
                self.assertEqual(desk.caps[index],row["answer"])
                centers.append(points[index].copy())
            for _ in range(9):
                desk.step(np.zeros(3))
            if v=="shift":
                words,points=heading(w,desk.frame())
                self.assertNotEqual(index,match(words,4,codes))
            self.assertEqual(desk.withdrawn,v=="cancel")
        self.assertTrue(all(np.array_equal(q[0],p) for p in q[2:]))
        self.assertFalse(np.array_equal(centers[0],centers[1]))

    def test_state_and_light_only(self):
        self.assertEqual(list(inspect.signature(move).parameters),["actor","region","image","st"])
        bank,w=paper()
        actor=PenTest(w)
        # This controlled test supplies the spelling instead of a fitted region.
        # It only checks simulation, display timing and withdrawal.
        j=next(j for j in take("plain") if task("plain",j)["task"]==4)
        r=task("plain",j)
        for v in ("normal","rotate","twice","missing","shift","cancel"):
            desk=Booth(bank,"plain",j,v)
            st=start(actor)
            desk.announce(r["texts"][-1],True)
            with patch("ferry_cell.perceive",return_value=preset(4,r["answer"])) as fake:
                for i in range(190):
                    u,st,raw=move(actor,None,desk.frame(),st)
                    if i==0:
                        self.assertFalse(u.any())
                    desk.step(u)
                    if desk.done or st.code:
                        break
                self.assertEqual(fake.call_count,1)
            if v in ("twice","missing","cancel"):
                self.assertFalse(desk.presses)
                self.assertFalse(desk.done)
            else:
                self.assertEqual(desk.selection,r["answer"])
                self.assertEqual(len(desk.presses),1)
            self.assertFalse(desk.down)


if __name__=="__main__":
    unittest.main()
