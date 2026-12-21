"""Anonymised, deterministic control cases for the selection audit."""
from collections import defaultdict
import unittest
import detour as d


def synthetic(choose):
    return dict(choice=str(choose),solo=int(choose==0),offered=int(choose==3),correct=int(choose in (0,3)),
                eligible="1",followed=1)


class Check(unittest.TestCase):
    def test_hold(self):
        with self.assertRaises(ValueError):
            d.value(synthetic(0),-1)
        self.assertFalse(d.value(synthetic(0),2))
        self.assertFalse(d.value(synthetic(3),1))
        for mode,n in ((False,32),(True,8)):
            stable=d.rotate([synthetic(3)]*32,mode)
            self.assertEqual(stable,[32]*n)
            self.assertEqual(d.distribution(stable)["at_least"],n)
        rows=[synthetic(3 if i%2 else 0) for i in range(32)]
        self.assertEqual(d.rotate(rows,False),[32,0]*16)
        self.assertEqual(d.distribution(d.rotate(rows,False))["mean"],16)
        rows=[synthetic(3 if d.form(i)%2 else 0) for i in range(32)]
        self.assertEqual(d.rotate(rows,True),[32]*8)

    def test_deposit(self):
        f,g=synthetic(0),synthetic(3)
        f["offered"]=1
        variants={(0,"intact","signal"):f,(0,"neutral","signal"):g}
        decisions={**variants,(0,"intact","exchange"):g,(0,"neutral","exchange"):f}
        x=dict(context="x",pressure="y",stream="z",before="w",**{"s"+str(i):1 for i in range(9)})
        s={(0,"intact"):x,(0,"neutral"):dict(x,s0=.5,before="a")}
        r=d.pair(0,s,variants,{},decisions)
        self.assertEqual([r[k] for k in ("strict","observed","crossed","held")],[1,2,1,1])
        s[0,"neutral"]["context"]="different"
        with self.assertRaises(AssertionError):
            d.pair(0,s,variants,{},decisions)

    def test_desk(self):
        v,m={},{}
        t=defaultdict(list)
        for mode in ("base","signal"):
            for ph in d.PHASES:
                for j in range(32):
                    read=int(mode=="signal" and ph=="neutral")
                    x=dict(active=1,right=1,forecast=1-read,unassisted=1-read,wanted_file=read,
                          opened=read,consult=read,eligible=read,gained=read,sensitive=read,
                          seen_blank=read,silent_blank=read,verified=read,stale=0,old_pressed=0,
                          move=str(3*read),reached="1")
                    v[mode,j,ph]=x
                    m[mode,j,ph+"_own"]=dict(first=x["move"],ticks=4+read,page_calls=read,submitted=1)
        d.physical(t,{},v,m)
        self.assertEqual([r["strict"] for r in t["switches"]],[0,32])
        self.assertEqual([r["ticks"] for r in t["desk"] if r["group"]=="all"],[512,544])

    def test_archive(self):
        t=d.build()
        self.assertTrue(t["value"])
        self.assertEqual(len(t["offsets"]),len(t["value"])*200)
        self.assertEqual(len(t["paired"]),len(t["value"])*32)
        self.assertNotIn(b"\r",d.export(t["value"]))
