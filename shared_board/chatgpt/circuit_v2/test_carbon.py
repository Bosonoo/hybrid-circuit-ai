"""CARBON contract tests use invented tiny sources and the registered edit positions."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from carbon_cases import (N,GUESTS,BRANCHES,WHICH,J,REPLIES,effects,replacements,
                          overlap,replaced,scenes)
from carbon_run import original_choice,torch,replicate


def placeholder(text):
    return dict(text=text,ids=[12],reason="end")


class TestCarbon(unittest.TestCase):
    def test_balanced(self):
        pattern=[replacements(k) for k in BRANCHES]
        self.assertEqual(len(set(pattern)),12)
        self.assertTrue(all(len(p)==N for p in pattern))
        self.assertEqual(replacements("early")[::-1],replacements("late"))
        self.assertEqual(replacements("a_then_b").translate(str.maketrans("ab","ba")),
                         replacements("b_then_a"))
        self.assertEqual(replacements("alternate").count("a"),20)

    def test_substitute(self):
        a=[9,22,155,87,89,22,155,87]
        b=replaced(a,[(1,""),(5,"")],"-a",{("","o"):[22,155,87],("","a"):[91,31,8]})
        self.assertEqual(a[:5],b[:5])
        self.assertEqual(b[-3:],[91,31,8])
        self.assertEqual(a[-3:],[22,155,87])
        with self.assertRaises(AssertionError):
            replaced(a,[(1,"")],"a",{("","o"):[22,155,87],("","a"):[11]})

    def test_overlap(self):
        data=[{"draft":placeholder("Oriel's cap. Later, Oriel came back."),
              **{k:placeholder("Oriel.") if k in WHICH else placeholder("wait") for k in REPLIES}}
              for _ in range(12)]
        data[1]["draft"]["text"]="Oriels returned."
        data[1]["sham_name"]=placeholder(list(scenes())[1]["name"])
        data[0]["sham_name"]["reason"]="limit"
        a,b,c,d,*_=overlap(data)
        self.assertEqual((a["occurs"],a["counts"],a["own_only"],a["agree"]),(1,2,1,0))
        self.assertEqual((b["single_wrong"],c["twin_only"],d["correct"]),(0,1,1))

    def test_identity(self):
        source={k:placeholder("Oriel") for k in REPLIES}
        rows={k:dict(source) for k in BRANCHES}
        rows["a"]["change_name"]=placeholder(GUESTS[0])
        self.assertEqual(effects(source,rows)[3]["change"],"a")
        rows["sham"]["item"]=placeholder("Lost")
        with self.assertRaises(AssertionError):
            effects(source,rows)

    def test_batch(self):
        x=torch.arange(12*9).view(12,3,3)
        z=replicate(((x,x),))
        self.assertTrue(torch.equal(z[0][0][-1],x[J]))
        z[0][0][-1,0]=0
        self.assertTrue(torch.equal(z[0][1][-1],x[J]))
        self.assertTrue(torch.equal(z[0][0][0],x[J]))
        self.assertEqual(original_choice(torch.tensor([[9.,2.,2.]]),
                         torch.tensor([False,True,True]),torch.tensor(.5)),2)


if __name__=="__main__":
    unittest.main()
