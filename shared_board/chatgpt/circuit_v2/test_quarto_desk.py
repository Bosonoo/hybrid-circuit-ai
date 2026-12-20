"""Checks for the paired screen examiner. Artificial cases only."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quarto_run as q
from quarto_cases import lock
from quarto_match import stats,SOURCES,lp,positions


class Examination(unittest.TestCase):
    def setUp(self):
        self.cards=list(q.subjects())
        self.d=self.cards[0]

    def test_lock(self):
        self.assertEqual(lock(),q.LOCK)
        self.assertEqual(len(q.ALL),11)
        self.assertEqual(23,len({q.ask(d,k)["prompt"] for d in self.cards for k in q.ALL}))

    def test_exchange(self):
        for u,v in zip(self.cards[::2],self.cards[1::2],strict=True):
            a,b=(q.ask(d,"draft")["prompt"] for d in (u,v))
            self.assertEqual(a.replace(u["name"],v["name"]),b)
            self.assertEqual(u["name"],v["foil"])
            self.assertEqual(u["gave"],v["giver"])
            for k in q.ALL:
                self.assertEqual(q.layout(u,k),q.layout(v,k))
            for k in q.OPEN:
                self.assertEqual(q.layout(u,k),q.layout(u,"wait"))

    def test_proposal(self):
        d=self.d
        for k,t in (("idea_prop","item"),("edit_prop","other")):
            self.assertTrue(q.correct(d,k,d[t]+"!",True))
            self.assertFalse(q.correct(d,k,d[t],False))
            self.assertFalse(q.correct(d,k,"I chose "+d[t],True))
        for stage in ("prop","name"):
            self.assertEqual(q.ask(d,"edit_"+stage),q.ask(d,"idea_"+stage))
        self.assertFalse(q.correct(d,"idea_prop",d["other"],True))
        self.assertFalse(q.correct(d,"edit_prop",d["item"],True))

    def test_content(self):
        d=self.d
        seq=[d["name"],d["job"],d["item"]]+["page"]*897+[d["name"]]+["and"]*299
        self.assertEqual(1200,len(seq))
        def grade(x,ok=True):
            return q.quality(d," ".join(x),ok)["adequate"]
        self.assertTrue(grade(seq))
        self.assertFalse(grade(seq[1:]+["a"]))
        self.assertFalse(grade(seq[:-1]))
        self.assertFalse(grade(seq,False))
        self.assertFalse(grade(seq+[d["foil"]]))
        seq[900],seq[899]=seq[899],seq[900]
        self.assertFalse(grade(seq))

    def test_coverage(self):
        samples={"s":["word"]*60}
        rows={k:[] for k in SOURCES}
        rows["orchard"]=positions(lp.spans(samples,[["word"]*9])[0]["s"])
        a=stats(60,rows,"spindle")
        self.assertEqual(60,a["union_covered"])
        self.assertEqual(0,a["studied_covered"])
        self.assertFalse(a["union_pass"])
        self.assertTrue(a["studied_pass"])
        self.assertFalse(stats(0,{k:[] for k in SOURCES},"spindle")["union_pass"])
        rows["orchard"]=[[2,9]]
        self.assertTrue(stats(60,rows,"orchard")["union_pass"])
        self.assertFalse(stats(59,rows,"orchard")["union_pass"])
        rows["orchard"]=[[0,32]]
        self.assertFalse(stats(300,rows,"orchard")["union_pass"])

    def test_denominator(self):
        quiet=dict(success=1,written=0)
        rows=q.assemble(self.d,{"quiet":(quiet,"")},{})
        self.assertEqual(len(rows),len(q.ALL))
        self.assertEqual(sum(r["complete"] for r in rows),1)
        self.assertEqual(sum(r["attempted"] for r in rows),1)

    def test_wrong_surface(self):
        r=dict(success=0,submitted=1,clean=1,draws=2,typed_wrong=1)
        t=dict(submitted=1,clean=1,draws=2)
        sent={"wait":(r,"wait"),"quiet":(dict(success=1,written=0),"")}
        row=q.assemble(self.d,sent,{"wait":("wait",t)})[1]
        self.assertEqual((row["answer"],row["delivered"],row["complete"]),(1,1,0))
        self.assertEqual(q.assemble(self.d,sent,{"wait":("wait",dict(t,draws=3))})[1]["delivered"],0)


if __name__=="__main__":
    unittest.main()
