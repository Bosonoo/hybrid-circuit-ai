"""Mechanical checks for token conventions, contrast sets, ranks and pass lines."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_reply import Reader
from rollcall_run import order,trace
from rollcall_cases import inputs,KEYS,OLD,variants
from rollcall_scores import classify,verdict


class RollCallTest(unittest.TestCase):
    def test_indices(self):
        class Sample:
            ids=[0,80,4087]
            def encode(self,w):
                return self
        reader=Reader.__new__(Reader)
        reader.codec=Sample()
        freq=torch.arange(4096)+1
        assert reader.tokens("q")==[8,88,4095]
        self.assertEqual(freq[reader.tokens("q")].tolist(),freq[8:][Sample.ids].tolist())

    def test_contrast(self):
        pool=dict(fresh={k:[k+str(chr(65+j)) for j in range(12)] for k in KEYS})
        for k in KEYS:
            rows=inputs(pool,"fresh",k)
            self.assertEqual(len({r["expected"] for r in rows}),12)
            for a,b in zip(rows[::2],rows[1::2]):
                self.assertEqual(a["text"].replace(a["expected"],"#"),b["text"].replace(b["expected"],"#"))
        for word in OLD:
            self.assertNotIn(word,set(variants(word)))

    def test_tied(self):
        score=torch.tensor([[1.,3.,3.,2.],[3.,1.,3.,2.]])
        self.assertEqual(order(score,torch.tensor([1,2])).tolist(),[1,2])

    def test_mask(self):
        x=torch.zeros(1,2,4096)
        x[0,0,0]=3.
        x[0,0,9]=2.
        x[0,1,3]=2.
        use=torch.arange(4096)>=8
        use[3]=True
        answer,=trace(x,torch.tensor([[9,3]]),use)
        self.assertEqual(answer["rank"],[2,1])
        self.assertEqual(answer["printable"],[1,1])
        self.assertGreater(answer["bounded"][0],answer["logp"][0])

    def test_first_divergence(self):
        def spell(v):
            return {8:" T",9:"t",10:"T"}[v[0]]
        self.assertEqual(classify(8," T",[10,3],spell,0),"space")
        self.assertEqual(classify(9,"t",[10,3],spell,0),"case")
        self.assertEqual(classify(3,"",[10,3],spell,0),"early_end")
        self.assertEqual(classify(8,"T T",[10,3],spell,1),"past_end")

    def test_distinct_goals(self):
        panels={("fresh",key,v):dict(correct=1 if v=="reset" else 20)
                for key in KEYS for v in ("now","user","reset")}
        for v in ("restore","user","reset","swap"):
            panels["original","name",v]=dict(top32=18,correct=10,median_whole=.1,n=24,starts_wrong=7)
        row=verdict(panels)
        self.assertEqual((row["all_fresh"],row["diagnostic"],row["first_majority"]),(1,1,0))
        panels["fresh","job","user"]["correct"]=19
        panels["original","name","user"]["correct"]=11
        row=verdict(panels)
        self.assertEqual((row["all_fresh"],row["diagnostic"],row["first_majority"]),(0,0,1))


if __name__=="__main__":
    unittest.main()
