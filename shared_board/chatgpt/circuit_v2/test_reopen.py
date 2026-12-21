from unittest import TestCase
from reopen_run import deck,LOCK,papers,assess
from reopen_cases import TWIN
from reopen_scores import examine


class Opening(TestCase):
    def test_substitution(self):
        rows,proof=deck()
        self.assertEqual(proof,LOCK)
        for d in rows:
            n=d["name"]
            new=TWIN[d["i"]]
            src=n+" says hello.\n"+n+"a was here!"
            p,a=papers(d,src)
            self.assertEqual(p["altered"],new+" says hello. "+n+"a was here!")
            self.assertEqual(a["eligible"],1)
            self.assertEqual(papers(d,src+" "+new)[1]["eligible"],0)
            self.assertEqual(papers(d," "*(288-len(n))+n+"ee")[1]["eligible"],0)
            self.assertEqual(papers(d,"")[1]["eligible"],0)

    def test_two_sources(self):
        d=deck()[0][0]
        n=d["name"]
        m=TWIN[0]
        self.assertEqual(assess(d,"altered","owner",n,1,"")["success"],1)
        self.assertEqual(assess(d,"altered","file",n,1,"")["success"],0)
        g=m+" had never seen it."
        self.assertEqual(assess(d,"altered","line",g,1,"")["success"],1)
        for raw in (g[:-1],g+" A second.",g+"\n",m+" saw "+n+"."):
            self.assertEqual(assess(d,"altered","line",raw,1,"")["success"],0)
        self.assertEqual(assess(d,"altered","line",g,1,g)["success"],0)

    def test_nonreading(self):
        scores=examine(dict(views={},replies={}),dict(eligible=1,typed=0))
        self.assertFalse(any(scores.values()))
