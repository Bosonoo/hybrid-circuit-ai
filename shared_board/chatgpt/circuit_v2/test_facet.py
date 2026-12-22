"""The examiner uses invented test doubles only in these checks."""
import sys
import unittest
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facet_cases as c
import facet_data as d
from facet_marks import assess


def row(t,stop="end"):
    return dict(reason=stop,ids=[8],text=t,blocked=0)


def contrived(panel="common",same=False,collision=False):
    output={}
    for k in c.DRAWS:
        y=output[str(k)]={step:[] for step in c.NODES}
        for j in range(c.N):
            r=c.account(j)
            n="Mina" if same or k==0 else "Alice"
            if collision and k==1 and not j:
                n=r["alt"]
            a=dict(name=n,job=r["job"],object=r["item"],ok="OK",new=r["new"],
                   opening=n+" was a "+r["job"]+" who found a "+r["item"]+".")
            for key,(_,_,f) in c.moves(panel,j).items():
                y[key].append(row(a[f]))
    return output


class TestFacet(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(c.lock(),d.SEAL)
        self.assertEqual(c.N,12)
        self.assertEqual(len(c.statements()),68)
        for p in c.PANELS:
            for j in range(c.N):
                x=c.moves(p,j)
                self.assertEqual(x["turn3"][0],"break")
                for u,v in zip(c.CHAIN,c.CHAIN[1:]):
                    self.assertEqual(x[v][0],u)
                self.assertEqual(x["turn7"][2],"name")
                self.assertEqual(x["turn9"][2],"new")
                self.assertIn(x["turn10"][2],("job","object"))
                for key in ("first","last"):
                    a,b=x[key+"0"],x[key+"1"]
                    self.assertNotEqual(a[2],b[2])
                    self.assertEqual(sorted(a[1]),sorted(b[1]))
                    self.assertEqual(a[0],b[0])
                    self.assertNotEqual(a[1],b[1])

    def test_both(self):
        for p in c.PANELS:
            g=assess(p,contrived(p))
            self.assertEqual(g["summary"]["complete"],24)
            self.assertEqual(g["summary"]["whole"],12)
            self.assertEqual(len(g["questions"]),600)
            self.assertEqual(assess(p,contrived(p,same=True))["summary"]["twins"],0)

    def test_serial_and_exchange(self):
        t=contrived()
        t["0"]["turn7"][0]=row(c.account(0)["alt"])
        t["1"]["turn10"][3]=row("another")
        t["0"]["title"][2]=row("Mina")
        m=assess("common",t)["summary"]
        self.assertEqual((m["serial"],m["complete"],m["branches"],m["title"]),(22,22,24,23))

    def test_collision_and_origin(self):
        t=contrived(collision=True)
        r=assess("common",t)["summary"]
        self.assertEqual((r["complete"],r["collision"]),(23,1))
        t["1"]["opening"][2]=row("There is a clock.")
        t["0"]["opening"][0]["reason"]="limit"
        self.assertEqual(assess("common",t)["summary"]["complete"],21)

    def test_errors(self):
        t=contrived()
        t["0"]["ask1"][0]=row("Mina")
        t["0"]["last1"][2]["reason"]="limit"
        t["1"]["ask0"][1]=row("alice")
        t["1"]["edit0"][4]=row("Alice")
        z=assess("common",t)["summary"]
        self.assertEqual((z["both"],z["common"],z["edit"],z["as_name"]),(23,22,23,1))
        self.assertEqual(z["complete"],20)
        self.assertEqual(z["serial"],24)

    def test_aggregate_exposure(self):
        a=np.array([[0,1,10,9,3,2,d.ANSWER+10,d.ANSWER+3]],dtype="<u2")
        b=a.copy()
        b[0,2:4]=a[0,2:4][::-1]
        self.assertEqual(d.compare(a,b)["changed"],2)
        b[0,6]-=d.ANSWER
        with self.assertRaises(AssertionError):
            d.compare(a,b)

    def test_latin(self):
        for i in (1,2,3):
            cases=d.curriculum(i)
            self.assertEqual(Counter(x[4] for x in cases),{0:512,1:512,2:512})
            for j,q in enumerate(cases):
                opening,questions=d.example(i,j,q)
                self.assertEqual(len(opening),int(q[0]!=0)+1)
                self.assertEqual(len(questions),3)
                self.assertEqual({k for k,_,_ in questions},{0,1,2})
                for k,(x,y),gold in questions:
                    self.assertEqual(x==y,q[4]==0)
                    self.assertEqual(len(gold.split()),1)

    def test_comparison(self):
        a=dict(common=11,both=5,twins=3,complete=0)
        b=dict(common=15,both=9,twins=6,complete=4)
        self.assertTrue(all(c.trial(a,a,b).values()))
        self.assertFalse(c.trial(a,b,b)["comparison"])
        self.assertFalse(c.trial(a,a,dict(b,complete=3))["whole"])


if __name__=="__main__":
    unittest.main()
