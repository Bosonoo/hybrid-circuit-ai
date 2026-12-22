"""RECTO causal and scoring controls on generated stand-ins."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recto_cases as t
from inset_cell import Reading,Pins,sheets,ascii_light


class Alphabet:
    def encode(self,u):
        return [int(s)+8 for s in u]


class Focus(unittest.TestCase):
    def test_surfaces(self):
        books=[dict(opening=dict(text="Lia."),story=dict(text="Tom."))]
        self.assertEqual(t.texts("return",books,[dict(request="Tell me.")]),
                          dict(own=["Lia.\nTom."],request=["Tell me."]))
        b=[dict(story=dict(text="Tom."))]
        self.assertEqual(t.texts("single",b,[{}])["own"],["Tom."])
        self.assertEqual(set(t.swap(x) for x in t.ROLES),set(t.ROLES))
        self.assertTrue(all(t.swap(x)!=x for x in t.ROLES))

    def test_copy(self):
        p=Pins(torch.ones(4096,64),Alphabet())
        def test(word,line,peak=1,draw=True):
            raw=ascii_light(line[:288])
            sheet=sheets([p.encode(raw)])
            v=torch.zeros(1,32)
            v[0,peak]=.8
            out=torch.zeros(1,10,4096)
            if draw:
                for n,k in enumerate(sheet.pieces[0,peak]):
                    out[0,n,k]=1.
            s=Reading(None,v,torch.ones(1),None,None)
            return t.examine(s,line,raw,0,word,"Bill",p,sheet,out)
        one=test("lamp","Bill lamp")
        self.assertEqual(sum(one[k] for k in t.EXAM[:7]),7)
        two=test("lamp","Bill lamp",0)
        self.assertEqual((two["spelling"],two["stopped"],two["name_top"],two["strongest"]),(0,1,1,0))
        self.assertEqual(test("lamp","Bill lamp",1,False)["spelling"],0)
        self.assertEqual(test("lamp","Bill "*32+"lamp")["slots"],0)
        self.assertEqual(test("lamp","Bill "*70+"lamp")["viewport"],0)
        self.assertEqual(test("photographer","Bill photographer")["stopped"],0)

    def test_refusal(self):
        original=dict(correct=1,strict=0,new_strict=0,repair=0,harm=0)
        missed=dict(correct=0,strict=0,new_strict=0,repair=0,harm=1)
        trial=dict(values=dict(own=missed,chosen=missed,direct=original))
        stats=t.score(trial,t.route(True,False,True))
        self.assertEqual(stats["veto"]["utility10"],9)
        self.assertEqual(stats["shift"]["utility10"],-1)
        self.assertEqual(stats["direct"]["utility10"],10)
        self.assertFalse(t.route(False,True,True)["veto"])

    def test_threshold(self):
        values=[]
        for r in (*t.ROLES,"all"):
            for k,v in zip(t.ROUTES,[40,42,41,45,43],strict=True):
                values.append(dict(what=r,arm=k,correct=v,harm=0,lost=1))
        self.assertEqual(t.decision(values,192)["passed"],1)
        self.assertEqual(t.decision(values,191)["passed"],0)
        next(r for r in values if r["arm"]=="veto" and r["what"]=="object")["harm"]=2
        self.assertEqual(t.decision(values,192)["passed"],0)


if __name__=="__main__":
    unittest.main()
