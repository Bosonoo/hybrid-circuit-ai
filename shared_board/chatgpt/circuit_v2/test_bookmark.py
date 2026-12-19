"""Independent checks of the three-turn experiment and its causal interventions."""
from collections import Counter
import unittest
from types import SimpleNamespace
import torch
from typeset import prototypes,shape_signs
from bookmark_trial import Notebook,alter
from bookmark_sheet import strip
from bookmark_cases import cases
from bookmark_scores import assess
from book_bookmark import actions,encode,samples
from books_data import ANSWER,BOT
from itertools import islice
from pad_scores import KEYS


class Tests(unittest.TestCase):
    def test_schedule(self):
        items=list(cases())
        self.assertEqual(len(items),64)
        self.assertEqual(Counter(v["initial"] for v in items),Counter({j:16 for j in range(4)}))
        for i,u in enumerate(items):
            p=items[i^1]
            self.assertEqual([u[k] for k in ("initial","interrupt","copy","colour")],
                             [p[k] for k in ("initial","interrupt","copy","colour")])
            self.assertNotEqual(u["note"].split()[0],p["note"].split()[0])
            self.assertEqual(u["note"].split()[1:],p["note"].split()[1:])
            self.assertTrue(all(0<len(u[k])<96 for k in ("write","interrupt","copy","colour")))
        self.assertEqual(len({u[k] for u in items for k in ("aside","note")}),96)

    def test_only_open_window_visible(self):
        n=32
        deck=Notebook("cpu",n)
        panel,_=deck.render(["Look."]*n,"clean")
        seed=SimpleNamespace(start_sheet=lambda n:())
        s=deck.start(seed,torch.arange(n)*0+2)
        s=s._replace(world=s.world._replace(step=s.world.step+2))
        tests=list(cases())
        for j in range(n):
            word=tests[j]["note"]
            s.lines[j,1,-len(word):]=torch.tensor([ord(a)-32 for a in word])
            s.counts[j,1]=len(word)
        t=alter(s,"twin")
        self.assertIs(t.world,s.world)
        self.assertTrue(torch.equal(t.lines[0,1],s.lines[1,1]))
        def pixels(state,mode="self"):
            return deck.see(panel,state,mode)[0].pixels[:,0]
        self.assertTrue(torch.equal(pixels(t),pixels(s)))
        self.assertTrue(torch.equal(pixels(alter(s,"blank")),pixels(s)))
        t=t._replace(screen=t.screen+1)
        deck.snapshot=t.counts[:,1].clone()
        bank=prototypes(torch.cat((deck.atlas[:2],shape_signs()[1][None,None].expand(2,1,16,8)),1))
        lit,ok=strip(pixels(t),bank)
        self.assertTrue(ok.all())
        self.assertTrue(torch.equal(lit,t.lines[:,1]))
        masked=pixels(t,"covered")
        self.assertTrue(torch.equal(masked[:,:112],pixels(t)[:,:112]))
        self.assertFalse(strip(masked,bank)[0].any())
        t.lines[:,1,-1]=65
        t.counts[:,1]+=1
        exposed=strip(pixels(t,"covered"),bank)[0]
        self.assertTrue((exposed[:,-1]==65).all())
        self.assertFalse(exposed[:,:-1].any())

    def test_training_causality(self):
        for x in ("red cup.","blue cup.",""):
            plan=actions(2,["Hi.",x],0,True,False)
            self.assertEqual([f.view for f in plan],[2,0,1,3,1,0,2])
            self.assertEqual([f.light for f in plan],["Hi.","","",x,"","","Hi."])
        samples0=list(islice(samples("bookmarks",Counter()),192))
        exclude={u[k] for u in cases() for k in ("note","aside","copy","colour","write","interrupt")}
        self.assertFalse(any(q in exclude for row in samples0 for _,q in row))
        codec=SimpleNamespace(encode_batch=lambda l:[SimpleNamespace(ids=[ord(t) for t in s]) for s in l])
        pages=0
        for row in encode(codec,samples0):
            inside=False
            for j,a in enumerate(row):
                piece=a&4095
                if piece==7:
                    if not inside:
                        self.assertTrue(0<(row[j-1]>>12&7)<=4)
                    inside=not inside
                    pages+=1
                if inside:
                    self.assertFalse(a&ANSWER)
                if piece==BOT:
                    self.assertFalse(a&ANSWER)
                if 4<=piece<=6:
                    self.assertTrue(a&ANSWER)
            self.assertFalse(inside)
        self.assertGreater(pages,50)

    def test_no_reopen_no_credit(self):
        r=dict(start=2,finish=2,ticks=10,levels="0"*64,before=["","B"],after=["a","B"],
               counts=[[0,1],[1,1]],attempts=[[5,0,2,65]],events=[[5,0,2,2,65,1]],
               forbidden=0,other=0,invalid=0,fault=False,begin=1,read=1,end=1,held=False)
        start=(2,r["before"],[0,1])
        self.assertEqual(assess(r,start,"a",0,True)[1]["stage"],"navigation")
        tab,enter,esc=KEYS
        keys=[esc,tab,enter,esc,tab,enter]
        views=[2,0,1,3,1,0,2]
        r.update(attempts=[[j,k,views[j],0] for j,k in enumerate(keys)]+[[9,0,2,65]],
                 events=[[j,k,views[j],views[j+1],0,0] for j,k in enumerate(keys)]+[[9,0,2,2,65,1]])
        self.assertTrue(assess(r,start,"a",0,True)[1]["correct"])
        r["held"]=True
        self.assertFalse(assess(r,start,"a",0,True)[1]["correct"])
