"""BLUELEAF continuation using the qualified QUICKCLASS implementation in one process.

This changes execution only. Same training checkpoints, stop conditions, stream
position, update rules and guided evaluations as the original trainer.
"""
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quickclass as q
from quickclass import p,w,t


def qualified(home):
    savings=q.allow(home)
    out=[]
    for i in range(1,4):
        folder=p.here(home,i,q.SPLIT)
        a=folder/"timed.json"
        b=folder/"fullspeed.json"
        first,more=w.read(a),w.read(b)
        key=["seed","source","ending","script","config"]
        assert all(more[k]==first[k]for k in key)
        assert first["mode"]=="check" and more["mode"]=="end"
        assert more["script"]==w.digest(Path(q.__file__)) and i==more["seed"]
        meta=w.read(folder/"start.json")["meta"]
        assert more["config"]==w.stamp(meta)
        assert meta["programs"]["blueleaf_train"]==w.digest(Path(p.__file__))
        assert len(first["results"])==2 and len({r["proof"]for r in first["results"]})==1
        assert all(len(r["training"])==64 for r in first["results"])
        r,=more["results"]
        assert r["accelerated"]and len(r["training"])==r["calls"]==900 and r["peak"]<6.5*2**30
        end=w.read(folder/"record1000.json")
        assert end["step"]==1000 and end["proof"]==r["proof"] and more["ending"]==w.digest(folder/"record1000.json")
        assert end["prior"]==more["source"]==w.digest(folder/"record100.json")
        out.append(dict(seed=i,gain=savings[i-1],first=w.digest(a),final=w.digest(b)))
    return out


class Job:
    def __init__(self,home,seed,arm):
        self.tests=qualified(home)
        self.place=p.here(home,seed,arm)
        self.meta=w.read(self.place/"start.json")["meta"]
        self.last,_,_,_=p.timeline(self.place,self.meta)
        assert self.last["step"]>=100
        self.seed,self.arm=seed,arm
        self.loop=q.Engine()
        self.record=p.record
        self.mark=0
        self.pause=0.
        self.top=0
        self.count=0
        self.blocks=0

    def sample(self,home):
        temp=q.guard(home)
        self.top=max(self.top,temp)
        if temp>=83:
            t0=time.monotonic()
            while temp>79:
                if time.monotonic()-t0>300:raise RuntimeError("cooling pause exceeded")
                time.sleep(2)
                temp=q.guard(home)
                self.top=max(self.top,temp)
            self.pause+=time.monotonic()-t0
            self.count+=1
        return temp

    def commit(self,*args):
        rec=self.record(*args)
        assert rec["step"]-self.last["step"]==self.loop.count-self.mark
        tag=self.place/f"fastblock{rec['window']}.json"
        doc=dict(seed=self.seed,source=self.arm,block=self.blocks,previous=self.last["record"],
                 start=self.last["window"],end=rec["window"],step=rec["step"],record=rec["record"],
                 updates=self.loop.count-self.mark,thermal_checks=self.count,paused=self.pause,peak=self.top,
                 compiled=self.loop.cold if self.blocks==0 else 0.,tests=self.tests,config=w.stamp(self.meta),
                 wrapper=w.digest(Path(__file__)),engine=w.digest(Path(q.__file__)))
        t.note(tag,doc)
        self.mark=self.loop.count
        self.last=rec
        self.blocks+=1
        self.count=self.top=0
        self.pause=0.
        return rec

    def run(self,private,home,limit):
        prev=p.tick,p.record,p.guard
        try:
            p.tick,p.record,p.guard=self.loop.tick,self.commit,self.sample
            p.run(private,home,self.seed,self.arm,"block",limit)
            assert self.last==p.timeline(self.place,self.meta)[0]
        finally:
            p.tick,p.record,p.guard=prev


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    private,home=map(Path,sys.argv[1:3])
    if sys.argv[3:]==["audit"]:
        print(qualified(home))
    else:
        assert len(sys.argv)==6
        Job(home,int(sys.argv[3]),sys.argv[4]).run(private,home,int(sys.argv[5]))
