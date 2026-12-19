"""Check edge chronology, numerical neutrality and corpus integrity."""
from collections import Counter
from itertools import islice,product
from pathlib import Path
import tempfile
import unittest
from hashlib import sha256
import json
import torch
import numpy as np
import book_pad as pb
import book_pad_data as lesson
from book_stream import ANSWER,CODE,read,train_cost,loss_weight
from book_cell import Rail,count,make
from pad_cases import examples,WAITS


class Identity:
    def encode_batch(self,ss):
        from types import SimpleNamespace
        return [SimpleNamespace(ids=list(s.encode())) for s in ss]


class Tests(unittest.TestCase):
    def test_paired(self):
        self.assertEqual(len(set(t for q,t in examples())),32)
        self.assertEqual(len(set(s for q,t in examples() for s in q)),64)
        self.assertTrue(all(len(s)<=95 and s.isascii() for s in [s for q,t in examples() for s in q]+WAITS))
        assert [pb.TAB,pb.ENTER,pb.ESC]==[lesson.TAB,lesson.ENTER,lesson.ESC]
        for z,dest,miss in product(range(4),range(2),[False,True]):
            plan=lesson.demo(z,dest,miss)
            self.assertEqual(plan[0],(2,z))
            self.assertEqual(plan[-1][1],2+dest)
            self.assertLessEqual(len(plan),5)
            assert all(k in (4,5,6) for k,_ in plan[1:])
            if z%2!=dest:
                self.assertEqual(sum(k==4 for k,_ in plan),1+int(miss))

    def test_hidden_labels_do_not_change_inputs(self):
        cmds=[]
        for dest,miss in product((0,1),(True,False)):
            v=lesson.Visit([("user","a"),("assistant","b")],[lesson.demo(0,dest,miss)])
            cmds.append(next(lesson.encode(Identity(),[v])))
        self.assertEqual(len(set(tuple(row[:5]) for row in cmds)),1)
        self.assertEqual(cmds[0][:5],[0,1,105,3,4098])
        self.assertEqual([c[5]&CODE for c in cmds],[5,5,4,4])
        self.assertEqual((cmds[2][5]>>12)&7,1)
        self.assertEqual((cmds[3][5]>>12)&7,2)
        self.assertEqual((cmds[2][6]>>12)&7,2)
        self.assertEqual((cmds[3][6]>>12)&7,4)
        self.assertEqual(cmds[3][-2:],[ANSWER+106,ANSWER+3])

    def test_pairs(self):
        x=pb.feedback(torch.arange(5))
        self.assertEqual(x.tolist(),[[0,0,0],[1,-1,-1],[1,1,-1],[1,-1,1],[1,1,1]])
        tags=torch.tensor([0,1,2,3,4+ANSWER,5+ANSWER,6+ANSWER,7,8])
        self.assertEqual(loss_weight(tags,devices=True).tolist(),[0,0,0,1,1,1,1,0,1])
        self.assertEqual(loss_weight(tags).tolist(),[0,0,0,1,0,0,0,0,1])

    def test_part(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            name="inkpad_000"
            vals=[0,1,8,3,4098,ANSWER+16389,ANSWER+8,ANSWER+3]
            def put(vals):
                b=np.array(vals,"<u2").tobytes()
                (p/(name+".u16")).write_bytes(b)
                (p/(name+".json")).write_text(json.dumps(dict(name=name,tokens=len(vals),documents=1,
                                                 alphabet="a",sha256=sha256(b).hexdigest())))
            put(vals)
            self.assertEqual(read(p,name,"a")[0].tolist(),vals)
            for i,f in [(4,2),(4,20482),(2,4104),(5,16389),(5,ANSWER+7)]:
                bad=vals.copy()
                bad[i]=f
                put(bad)
                with self.assertRaises(ValueError):
                    read(p,name,"a")

    def test_neutral(self):
        torch.manual_seed(765)
        a=Rail(fast=False)
        b=make("pad",fast=False)
        pb.transplant(b,a)
        self.assertEqual(count(b)-count(a),3*b.d)
        packed=torch.tensor([[0,1,8,3,4098,ANSWER+16389,ANSWER+8,ANSWER+3]])
        with torch.no_grad():
            expected,prev=a(packed[:,:-1]&CODE)
        actual,after=b.practice(packed[:,:-1],None)
        self.assertTrue(torch.equal(actual,expected))
        self.assertTrue(all(torch.equal(x,y) for p,q in zip(prev,after) for x,y in zip(p,q)))
        loss=train_cost(actual,packed[:,1:],answers=True,devices=True)
        loss.backward()
        self.assertGreater(b.lamps.weight.grad.norm().item(),0)
