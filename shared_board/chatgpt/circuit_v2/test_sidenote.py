"""SIDENOTE lexical controls, with no prior settings or weights needed."""
from pathlib import Path
import unittest
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sidenote_scores import matches,cases,one,summarize,REPLIES


def word(t):
    return {"text":t,"reason":"end"}


class TestSidenote(unittest.TestCase):
    def test_empty(self):
        row=matches(["a","b"],[],"a",True)
        self.assertEqual((row["whole"],row["opening"],row["ending"]),(1,-1,-1))

    def test_both_windows(self):
        x=["nola"]+["old"]*199
        y=["test"]*199+["nola"]
        q=matches(x,y,"nola",True)
        self.assertEqual((q["whole"],q["opening"],q["ending"],q["head200"],q["tail200"]),
                         (3,1,2,1,2))
        self.assertEqual(matches(x,y[1:],"nola",True)["head200"],-1)
        self.assertEqual(matches(x,y,"nola",False)["tail200"],-1)

    def test_comparison(self):
        a=one(["nola"],["lost"],"nola","nine",set(),"nola")
        b=one(["nola"],["lost"],"nola","nine",{"nola"},"nola")
        c=one(["nola"],["lost"],"nola","nola",set(),"nola")
        d=one(["not"],["late"],"not","nola",set(),"not")
        summary=summarize([a,b,c,d])
        self.assertEqual([summary[k] for k in ("n","exact","wrong","eligible","ending_own","above")],
                         [4,1,3,1,1,1])

    def test_cost_of_exclusion(self):
        samples=[{k:word("Ok") for k in ("draft",*REPLIES)} for _ in range(12)]
        x=samples[0]
        x.update(draft=word("Nola's turn."),change_name=word("Nola."),sham_name=word("Nola"))
        self.assertEqual(cases(samples,"long")[0]["ending"],0)
        samples[1]["draft"]=word("Two words.")
        samples[1]["sham_prop"]=word("Nola")
        normal,other,together,*_=cases(samples,"long")
        self.assertEqual(normal["ending"],1)
        self.assertEqual((other["excluded"],together["excluded"]),(1,1))
        x["sham_name"]["reason"]="limit"
        self.assertEqual(cases(samples,"long")[2]["agree"],0)


if __name__=="__main__":
    unittest.main()
