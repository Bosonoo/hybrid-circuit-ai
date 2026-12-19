"""Programmed contact controls only. These never provide a terminal to a measured policy."""
import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from jot_cases import layout,visits,CAP,stamp
from jot_lessons import ANSWER,row
from jot_pack import exclusions
from jot_world import Notebook
from jot_cell import Clerk,launch,visible_page
from keyway_world import atlas
from keyway_cell import lattice
from galley_run import codes


class Fixture(unittest.TestCase):
    def test_exclusions(self):
        self.assertEqual(stamp(),"c875f033b0108b947ed4f78ba59df56c9239b512350d9b479c4d674bd5a87418")
        self.assertEqual(len(exclusions()),138)
        self.assertEqual({tuple(layout(i)[k] for k in ("face","left","delay")) for i in range(16)},
                         {(x,y,z) for x in range(2) for y in (False,True) for z in (0,16)})

    def test_observation_not_supervised(self):
        encode=lambda s:tuple(map(ord,s))
        out=row(("read","how","blue","", "word"),encode)
        self.assertEqual(out,[1,104,111,119,3,2,ANSWER|4,7,98,108,117,101,7,ANSWER|5,
                             *[v|ANSWER for v in (119,111,114,100,3)]])
        wait=row(("hold","how","blue","","yes"),encode)
        self.assertNotIn(ANSWER|4,wait)
        self.assertNotIn(7,wait)

    def test_blind_and_occluded(self):
        bank=np.zeros((6,95,16,8),np.uint8)
        for i in range(0,16,2):
            w=Notebook(bank,layout(i))
            w.request("Hello.")
            a=w.frame()
            w.note="any note"
            w.changed=True
            self.assertTrue(np.array_equal(a,w.frame()))
            self.assertEqual(len(lattice(a)),50)
            w.x,w.y=w.button
            centre=launch(w.frame(),0)
            self.assertTrue(np.array_equal(centre,w.button))
            w.step(np.array([0.,0.,.7]))
            w.step(np.array([0.,0.,.3]))
            self.assertEqual(visible_page(w.frame()),1)
            self.assertTrue(np.array_equal(launch(w.frame(),1),w.button))
            w.cover=w.changed=True
            a=w.frame()
            w.note="alternative"
            w.changed=True
            self.assertTrue(np.array_equal(a,w.frame()))
            self.assertFalse(w.focus)
            self.assertRaises(AssertionError,w.request,"can not reopen")


def fixture(root):
    """Deliberately privileged script to check pixel and motor feasibility.

    Replace only the choice of the next contact and keep reading pixels. There
    is no learned language credit for this method, even with a learned hand.
    """

    class Known(Clerk):
        def electrical(self,st,tokens):
            self.charges.extend(tokens)
            k=self.out.pop(0) if self.out else -1
            return st._replace(token=k)

    bank,_=atlas(root)
    for arm in ("rivetbase","equalres"):
        for seed in (1,2,3):
            model=Known(root,arm+str(seed))
            errors=0
            ticks=0
            exact=0
            for r in visits()[::2]:
                world=Notebook(bank,layout(r["index"]))
                state=model.birth()
                encode=lambda s:model.port.encode(codes(s))
                first=r["old"]
                change=r["new"]
                for kind,name,edit,reply in (
                    ("write","start",first,"OK"),("sum","sum","",r["answer"]),
                    ("hold","leave","","wait"),("edit","replace",change,"OK"),
                    ("read","look","",change.split()[r["column"]]),("read","look","","unknown")):
                    hidden=reply=="unknown"
                    world.cover=hidden
                    old=world.note
                    q=r[name]
                    turn=(kind,q,"" if hidden else old,edit,reply)
                    packet=row(turn,encode)
                    model.out=[i&4095 for i in packet if i&ANSWER]
                    model.charges=[]
                    world.request(q)
                    tail=0
                    for t in range(CAP+32):
                        if world.done:
                            tail+=1
                        elif t>=CAP:
                            break
                        a,state=model.act(world.frame(),state)
                        world.step(a)
                        if state.issue or tail==32:
                            break
                    ticks+=t+1
                    same=(world.send==reply and world.note==(edit or old) and not state.issue
                          and world.done and not world.down and not world.pending and not world.missed
                          and not world.early and tail==32 and model.charges==[k&4095 for k in packet])
                    if not same:
                        print("failure",arm,seed,r["index"],name,state.issue,world.opens,world.saves,
                              world.home,world.missed,world.early,len(model.out),len(model.charges),len(packet),
                              flush=True)
                        errors+=1
                        break
                    exact+=1
            print("supplied actions",arm,seed,exact,48,errors,ticks,flush=True)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--fixture":
        fixture(Path(sys.argv[2]))
    else:
        unittest.main()
