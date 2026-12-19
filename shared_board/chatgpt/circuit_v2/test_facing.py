"""Check the longer training lesson without accessing a scored weight."""
import unittest
import torch
from types import SimpleNamespace
from collections import Counter
from itertools import islice
from random import Random
import book_bookmark as short
from book_facing import samples,SALT,note,journey
from book_pad_data import Visit
from books_data import ANSWER,BOT,END
from book_stream import loss_weight
from margin_cases import cases


class Tests(unittest.TestCase):
    def test_equal_echo_novel_prefix(self):
        r=Random(SALT)
        z=2
        a,b=next(iter(cases()))["note"],list(cases())[1]["note"]
        u=journey(z,["aside",a],0,True,True)
        v=journey(z,["aside",b],0,True,True)
        self.assertEqual([e.key for e in u],[e.key for e in v])
        self.assertEqual(u[:4],v[:4])
        self.assertEqual(u[5:],v[5:])
        self.assertEqual(u[-1],v[-1])
        self.assertEqual(u[-1].view,2)
        self.assertEqual([(x.view,x.light) for x in u if x.view==3],[(3,a)])
        self.assertEqual([(x.view,x.light) for x in v if x.view==3],[(3,b)])
        for i in range(100):
            p=note(r)
            self.assertLessEqual(len(p),56)
            self.assertEqual(p[-1],".")
            if p.count(".")==3:
                self.assertFalse(p.split(". ")[-1].startswith(("at ","on ","by ","in ","near ","beside ")))

    def test_disjoint(self):
        audit=Counter()
        subset=list(islice(samples("facing",audit),400))
        self.assertTrue(all(audit[k]>=50 for k in ("all","select")))
        self.assertTrue(audit["long_light"]>=100)
        self.assertGreater(audit["empty"],10)
        reserved={v[k].lower() for v in cases() for k in ("write","interrupt","copy","colour","note","aside")}
        for v in subset:
            self.assertFalse(reserved.intersection(s.lower() for _,s in v))
            self.assertFalse(reserved.intersection(e.light.lower() for steps in v.views for e in steps))

    def test_observation_is_not_answer(self):
        mock=SimpleNamespace(encode_batch=lambda terms:[SimpleNamespace(ids=[ord(c) for c in w]) for w in terms])
        v=Visit([("user","a"),("assistant","b")],[journey(2,["chat","two. long. sentences."],0,True,False)])
        seq=torch.tensor([next(short.encode(mock,[v]))])
        self.assertEqual((seq&4095).eq(BOT).sum().item(),1)
        edge=(seq&4095).eq(7).long()
        hidden=(edge.cumsum(-1)%2==1)|edge.bool()
        self.assertEqual(edge.sum().item(),6)
        self.assertFalse((seq[hidden]&ANSWER).any())
        self.assertEqual(seq[0,-1],END+ANSWER)
        self.assertFalse((loss_weight(seq,None,True)*((seq&ANSWER)!=0))[hidden].any())
