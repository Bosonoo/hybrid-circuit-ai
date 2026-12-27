"""Cheap CPU checks for the no-answer channel and SCENECHECK's branch bookkeeping."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scenecheck_read as r
import test_scenecheck_public as p
from scenecheck_read import c,torch,s


class Loop:
    def __init__(self):
        self.x=torch.zeros(12,1,dtype=torch.int64)
        self.ticks=0
        self.buf=torch.zeros(12,4)

    def pick(self):
        x=self.buf[:,0].long()
        ids=torch.where(x>=(torch.arange(12).view(-1)*2),3,9)
        return torch.zeros(12,4096).scatter_(1,ids[:,None],2.)

    def advance(self,lines,state):
        self.buf.copy_(state)
        return self.pick(),self.buf.clone()

    def one(self):
        self.buf[:,0].add_(1.)
        return torch.cat((self.pick(),self.buf),dim=1)


def check():
    assert c.digest(c.deck())==r.FIXED and not c.check()
    a,b=Loop(),Loop()
    state=torch.zeros(12,4)
    mask=torch.ones(4096,dtype=torch.bool)
    x,y=r.solution(a,mask,[],state,12)
    u,v=s.answer(b,mask,[],state)
    assert x==u and torch.equal(y,v) and a.ticks==b.ticks==12 and not state.any()
    x,y=r.solution(a,mask,[],state)
    assert [line.index(3)for line in x["ids"]]==list(range(0,24,2)) and not state.any()
    example=c.short("both",0)[0]
    who,other=example["worker"],example["other"]
    def generated(text):return dict(text=text,reason="end",ids=[14],blocked=0)
    for h in (who,other):
        text=f'{h} used the {example["tool"]}. The parcels {example["effect"]}.'
        actual=r.reported(example,generated(text))
        assert actual["service"]==actual["consequence"]==(h==who)
        assert actual["wrong"]==(h==other)
    # Fake histories with both an improvement and a lost case.
    false=dict(visit=0,quiet=1)
    true=dict(visit=1,quiet=0)
    assert p.delta(dict(enumerate([true,false,true])),
                   dict(enumerate([false,true,false])),"visit")== (2,1)
    t={"runs":[dict(seed=1,arm="whole")],"brief":[],"writing":[]}
    for k in c.KINDS:
        for j in range(24):
            vals={v:1 for v in p.SHORT}
            vals.update(probe="0"*64,emitted=8,blocked=0,wrong=0)
            t["brief"].append(dict(seed=1,arm="whole",kind=k,j=j%12,z=j//12,**vals))
    for path in c.PATHS:
        for j in range(24):
            good=int(j%12<3 and path=="solution")
            vals={v:0 for v in p.LONG}
            vals.update(form=1,quiet=1,stated=1,tape="0"*64,ground=good,cause=good,both=good,
                        pre_ok=1,visit=good,pre_emitted=int(path!="direct"))
            t["writing"].append(dict(seed=1,arm="whole",path=path,z=j//12,j=j%12,**vals))
    assert all(row["met"]for row in p.summarize(t)["contrast"])
    t["writing"][24+10]["quiet"]=0
    assert all(not row["met"]for row in p.summarize(t)["contrast"])
    print("SCENECHECK sampler, opposition, scoring and unsafe contrast checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
