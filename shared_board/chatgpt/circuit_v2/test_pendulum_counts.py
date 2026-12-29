"""PENDULUM gate regression: matched repairs, unsafe activation and unconditional quiet."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pendulum_counts as p


def dummy(j,policy):
    batch=[]
    for idx,(kind,topic,n,k,t,y,pos,clock)in enumerate(p.schedule(1,j)):
        r=dict(seed=1,j=j,idx=idx,kind=kind,panel=topic,n=n,k=k,request=p.pin(t),
               goal=y,clock=clock,bank="none")
        length=p.target(1,j,y)[1]
        for a in p.ARMS:
            value=y
            if a!="turn" and topic in p.EXAMS and j<4 and k%4==0:value=1
            if a=="turn":
                if policy=="quiet":value=1
                if policy=="unsafe"and topic=="extend"and k==1:value=3
                if policy=="unsafe"and topic=="recombine"and clock=="pause"and k==1:value=3
            ok=int(value==y and y>=2)
            obs=dict.fromkeys(p.FIELDS,0)
            obs.update(read=6,selected=value,expected=length,depth=length,logical=length,
                       site=pos,inner=ok,gap=ok*7)
            for z,v in obs.items():r[a+"_"+z]=v
        batch.append(r)
    return batch


def fake(which):
    groups=[];diffs=[]
    for j in range(24):
        src=dummy(j,which)
        state=p.readback(1,j,src,{})
        g,d=p.summarize(1,j,state)
        groups.extend(g);diffs.extend(d)
    key=("seed","panel","clock","arm")
    summary=p.aggregate(groups,key,("j","code"))
    changes=p.aggregate(diffs,key+("base",),("j",))
    relative,gates=p.decide(1,summary,changes)
    return relative,next(r for r in gates if r["tested"])


class Checks(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(p.audit(1),p.STAMP)
        self.assertEqual(len(p.ARMS),7)
        self.assertEqual(p.COUNT,11904)
        for i in range(1,4):self.assertEqual(p.materials(i)["distinct"],4096)

    def test_conjunction(self):
        win,good=fake("perfect")
        self.assertEqual((win["gain"],good["advance"]),(16,1))
        bad,weak=fake("unsafe")
        self.assertEqual((bad["relative"],weak["unwanted"],weak["advance"]),(0,48,0))
        _,quiet=fake("quiet")
        self.assertEqual((quiet["minimum"],quiet["unwanted"],quiet["advance"]),(0,0,0))

    def test_identity(self):
        b=dummy(0,"perfect")
        v=next(r for r in b if r["clock"]=="pause")
        v["positive_drives"]="other"
        with self.assertRaises(AssertionError):p.readback(1,0,b,{})
        v["positive_drives"]=0
        b[0]["goal"]=101
        with self.assertRaises(AssertionError):p.readback(1,0,b,{})


if __name__=="__main__":unittest.main()
