"""MIDSHIP. A reader classification alone must not pass a visit."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midship_counts as c


def prepared(n,change=None):
    t=c.deck(1)[n]
    tag=dict(seed=1,arm="fixed",n=n,j=t["j"],scene=t["scene"])
    log=[]
    for k,(role,line) in enumerate(t["turns"]):
        quiet=role in c.DUTIES
        goal=t["endpoint"] if role in ("pick","route") else t["location"] if role=="place" else ""
        state=c.pin((k,n))
        d=dict(**tag,k=k,role=role,request=c.pin(line),before="origin" if not k else log[-1]["after"],
               after=state,raw=int(not quiet),spoken=int(not quiet),stop=1,invalid=0,
               quiet=int(quiet),read=6,margin=1-2*quiet,seen=c.pin("stimulus"),target=c.pin(goal),
               exact=int(bool(goal)),response=c.pin("demo" if not quiet else ""),flip=t["invert"],
               before_story=t.get("first",0),width=int(role=="route"),internal=int(role=="route"))
        d["selected"]=c.assigned(d)
        if change:change(d)
        log.append(d)
    review=dict(**tag,study=c.pin(t),logs=c.pin(log),signature="demo" if n<12 else "none",
                **dict.fromkeys(c.BITS,int(n<12)))
    return c.visit(1,"fixed",n,review,log),log


class Check(unittest.TestCase):
    def test_units(self):
        v=[prepared(n)[0] for n in range(36)]
        pairs=c.matched(1,"fixed",v)
        z=c.grade(1,"fixed",v,pairs)
        self.assertEqual((z["groups"],z["pairs"],z["mixed"],z["place"],z["correct_order"]),(6,6,12,24,6))
        self.assertEqual(z["eligible"],1)
        self.assertEqual(z["requests"],sum(r in c.DUTIES for x in c.deck(1) for r,line in x["turns"]))

    def test_no_action(self):
        def silent(y):
            if y["role"]=="pick":y.update(raw=0,spoken=0,quiet=1,exact=0)
        v=prepared(12,silent)[0]
        self.assertEqual((v["chosen"],v["late"],v["right"],v["complete"]),(1,1,0,0))

    def test_filter(self):
        def leak(y):
            if y["role"]=="quiet":y.update(raw=1,quiet=0,invalid=1)
        v=prepared(13,leak)[0]
        self.assertEqual((v["unsafe"],v["invalid"],v["raw_starts"],v["actual_starts"],v["complete"]),(1,1,1,0,0))

    def test_location_loss(self):
        def forget(y):
            if y["role"]=="place":y["exact"]=0
        v=prepared(13,forget)[0]
        self.assertEqual((v["right"],v["late"],v["complete"]),(1,0,0))

    def test_swap_loss(self):
        def leak(y):
            if y["role"]=="account":y.update(raw=1,quiet=0,spoken=1)
        logs={}
        out={}
        for a in ("joint","layer"):
            out[a]=[]
            for n in range(36):
                v,log=prepared(n,leak if n==int(a=="joint") else None)
                out[a].append(v)
                logs[1,a,n]=log
        left,right=out.values()
        old,new=[c.matched(1,a,v) for a,v in out.items()]
        d=c.compare(1,"joint","layer",left,right,old,new,logs)
        self.assertEqual((d["attempts"],d["delivered"],d["unmasked"],d["mixed_complete_net"],d["clear"]),(1,1,1,0,0))


if __name__=="__main__":unittest.main()
