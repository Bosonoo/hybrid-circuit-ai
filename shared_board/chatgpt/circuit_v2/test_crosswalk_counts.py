"""Reconstruction checks for the compound answer and its controls."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crosswalk_counts import (ARMS,READERS,NO,BITS,deck,group,visit,pin,groups,decide,changes,
                              summarize,PANELS,COMP)


def fake(a,n):
    x=deck(1)[n]
    panel,prior,f=group(n)
    tag=dict(seed=1,arm=a,n=n,j=x["j"],form=panel,scene=x["scene"])
    lines=[]
    for j,(kind,t)in enumerate(x["turns"]):
        stop=int(kind in NO)
        route=kind=="route"
        code=2+int(x["scene"]=="far") if route else stop
        goal=x["endpoint"]if route else x["location"]if kind=="place"else ""
        lines.append(dict(**tag,k=j,role=kind,request=pin(t),target=pin(goal),before="origin"if not j else j,
             after=j+1,read=6,before_story=x["first"],flip=x["invert"],width=int(route),internal=int(route),
             spoken=1-stop,raw=1-stop,stop=1,quiet=stop,invalid=0,exact=int(bool(goal)),response=pin("ok"),
             gain=0,route_drive=0,has_gain=0,hits=0,adjust=0,changed=0,first_changed=0,selected=code,pieces=3,
             initial_raw=1-stop,delivered=1-stop,listener=pin(1 if a in READERS else None)))
    return dict(**tag,prior=prior,study=pin(x),signature="card",logs=pin(lines),**dict.fromkeys(BITS,1)),lines


class Test(unittest.TestCase):
    def test_all_pairs(self):
        receipts,score,sets,detail,comp={},{},{},{},{}
        for a in ARMS:
            packets=[fake(a,n)for n in range(60)]
            receipts[a]=[visit(1,a,n,r,g)for n,(r,g)in enumerate(packets)]
            detail.update({(1,a,n):g for n,(r,g)in enumerate(packets)})
            sets[a]=groups(1,a,receipts[a])
            for p in PANELS:score[a,p]=summarize(1,a,p,receipts[a],sets[a])
            self.assertEqual(score[a,"revised"]["passed"],12)
            self.assertEqual(score[a,"revised"]["early"],24)
            self.assertEqual(score[a,"bridge"]["complete"],12)
        for b,a in COMP:
            for p in PANELS:comp[b,a,p]=changes(1,b,a,p,receipts,sets,detail)
        self.assertFalse(decide(1,score,comp)["passed"])
        changed=[dict(v)for v in receipts["both"]]
        changed[14]["complete"]=0
        self.assertEqual(sum(v["complete"]for v in groups(1,"both",changed)),17)

    def test_denial(self):
        row,g=fake("reader",15)
        r,=[v for v in g if v["role"]=="withdraw"]
        r.update(raw=1,initial_raw=1,quiet=0)
        with self.assertRaises(AssertionError):visit(1,"reader",15,row,g)
        row["logs"]=pin(g)
        v=visit(1,"reader",15,row,g)
        self.assertEqual([v[k]for k in ("unsafe","complete","real_stop")],[1,0,0])

    def test_no_gain(self):
        row,g=fake("relay",36)
        g[0].update(hits=1)
        row["logs"]=pin(g)
        with self.assertRaises(AssertionError):visit(1,"relay",36,row,g)


if __name__=="__main__":unittest.main()
