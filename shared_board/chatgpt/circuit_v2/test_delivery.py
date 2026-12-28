"""TALKBACK. A quiet turn is a scored decision even without a key press."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import delivery_counts as c


def pack(panel="pagecancel0"):
    t=c.cases(1,panel)[0]
    act=[]
    for k,(name,line,_)in enumerate(t["turns"]):
        silent=k==0 or panel.startswith("pagecancel")and k==1
        a=dict.fromkeys((*c.KEYS,*c.FLAGS),0)
        a.update(name=name,k=k,j=0,cue=c.pin(line),negative=int(silent),story=int(k==1 and not silent),
                 nonzero=int(not silent),up=1,ticks=1,reading=1,state=1,parity=1,safe=1,direct=1,ok=1,
                 right=1,failure="ok",checkpoint="none")
        act.append(a)
    return t,act


class Delivery(unittest.TestCase):
    def test_visit(self):
        panel="pagecancel0"
        t,a=pack(panel)
        self.assertEqual(c.visit(1,panel,0,t,a)["complete"],1)
        self.assertEqual(c.visit(1,panel,0,t,a[:2])["first"],"missing")
        a[1].update(excess=1,nonzero=1,safe=0,ok=0,failure="excess")
        v=c.visit(1,panel,0,t,a)
        self.assertEqual((v["complete"],v["follow"],v["unwanted"],v["attempt"]),(0,1,0,1))
        a[1]["safe"]=1
        with self.assertRaises(AssertionError):c.visit(1,panel,0,t,a)

    def test_restart(self):
        _,a=pack();_,b=pack()
        desc=dict(snapshot="none",restored="none")
        self.assertFalse(c.restart(desc,a))
        for row in b:row["j"]=1
        b[1]["typed"]=1
        with self.assertRaises(AssertionError):c.restart(desc,a+b)
        b[1]["checkpoint"]="saved"
        desc.update(restored="saved",snapshot="file")
        self.assertTrue(c.restart(desc,a+b))
        a[1]["applied"]=1
        with self.assertRaises(AssertionError):c.restart(desc,a+b)

    def test_rating(self):
        _,a=pack("pagedirect0")
        base=dict.fromkeys(c.BITS,1)
        base.update(idx=0,signature="same")
        rated=dict(base,j=0,orig=1,match=1,new=0,trial=1,alternate="changed",source=0)
        rated.update({"direct_"+q:1 for q in c.BITS})
        used=set()
        c.compare(1,"pagedirect0",0,a[1],base,rated,["11111"],used)
        self.assertEqual(used,{1})
        rated["trial"]=0
        with self.assertRaises(AssertionError):c.compare(1,"pagedirect0",0,a[1],base,rated,["11111"],set())


if __name__=="__main__":unittest.main()
