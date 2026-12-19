import unittest
import torch
from fireside_cases import stamp,visits,judge
from fireside_run import serialize,restore,check_record,conversation
from fireside_scores import EXPECTED


class TestFireside(unittest.TestCase):
    def test_corpus(self):
        self.assertEqual(stamp(),EXPECTED)
        cases=sorted(visits())
        self.assertEqual(len(cases),16)
        for a,b in zip(cases[::2],cases[1::2],strict=True):
            self.assertEqual(a[0],b[0])
            self.assertNotEqual(a[2],b[2])
            self.assertEqual(a[2][-1][0],b[2][-1][0])
        for _,_,rows in cases:
            for q,rule in rows:
                self.assertFalse(judge(rule,""),q)
                if rule[0]=="one":
                    self.assertTrue(judge(rule,rule[1]+"."))
                elif rule[0]=="number":
                    self.assertTrue(judge(rule,str(rule[1])))
                else:
                    self.assertFalse(judge(rule,"No."))

    def test_group_by_task(self):
        from unittest.mock import patch
        from fireside_scores import summary
        import types
        # Both versions of one topic, plus one side each of two other topics.
        rows=[[dict(text=[8],n=1,reason="end")]*6 for q in visits()]
        values=[f=="walk" or f=="visitor" and i==0 or f=="message" and i==1
                for f,i,_ in visits() for j in range(6)]
        doc=dict(run="demo1",packet=stamp(),rows=rows,device=False,updates=0,weights="demo",
                 seconds=1,restart=dict(initial=0,final=0,mismatch=0,bytes=100))
        with patch("fireside_scores.judge",side_effect=values):
            out,_=summary(doc,types.SimpleNamespace(decode=lambda ids:"sample"))
        self.assertEqual(out["histories"],4)
        self.assertEqual(out["pairs"],1)

    def test_limits(self):
        self.assertTrue(judge(("shadow",),"The lamp moves, so the light comes from a different direction."))
        self.assertFalse(judge(("ask","kite"),"What is the colour?"))
        self.assertFalse(judge(("ask","kite"),"What kite? Which kite?"))
        self.assertTrue(judge(("ask","kite"),"What colour is your kite?"))
        self.assertFalse(judge(("story","Zilo","rabbit","glove"),"Zilo the rabbit found the glove. "*12))

    def test_recovery(self):
        s=((torch.rand(4,5),torch.rand(4,3)),(torch.rand(4,10),torch.ones(4,1)))
        r=restore(serialize(s),s)
        self.assertEqual(check_record(s,r),0.)
        r[0][0].add_(2.)
        self.assertGreater(check_record(s,r),1.9)
        with self.assertRaises(AssertionError):
            restore(serialize(s),s[:1])

    def test_dialogue(self):
        calls=[]
        class Sample:
            def tokens(self,q):
                return [ord(q)]
            net=None
            def initial(self,n):
                return ((torch.zeros(n,1),),)
            def generate(self,rows,previous,limit):
                calls.append(rows)
                t=(previous if previous else self.initial(len(rows)))[0][0]
                return [dict(text=[int(x)+8],reason="end",n=1) for x in t],((t+1,),)
        def model():
            x=Sample()
            x.net=x
            return x
        answers,save=conversation(model(),model,[list("ABCDEF"),list("UVWXYZ")])
        self.assertEqual([x["text"][0] for x in answers[0]],list(range(8,14)))
        self.assertEqual(save["mismatch"],0)
        self.assertEqual(len(calls),7)
        self.assertEqual(calls[0][0],[0,1,65,3,2])
        self.assertEqual(calls[-1][0],[1,70,3,2])


if __name__=="__main__":
    unittest.main()
