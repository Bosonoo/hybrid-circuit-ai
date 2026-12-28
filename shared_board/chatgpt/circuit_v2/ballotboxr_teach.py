"""BALLOTBOXR. Same frozen activations, with a counterbalanced lesson order."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_cases as change
from ballotbox_teach import selected,torch,pin,fingerprint,views,BATCH,BLOCKS,TOTAL,schedule,update,measure

PINS=("23b8456e26491077f183b71f053bd770a784fbd7c7f7c315468cd8fc77d3511f",
      "d94b76a82607dbe11d27e99a9154134452b3d2b2d9afc3bf559befa4ec724b9b",
      "682e4283e04942afd73bfcafd5de6b8177670e9f8e38530a7a5cbce16f93fa36")


def materials(i):
    lessons=change.make(i)
    assert pin(lessons)==PINS[i-1]and len(lessons)==TOTAL
    spans=[selected(line,y)if j%22>=14 else(-1,-1)for j,(line,y)in enumerate(lessons)]
    return lessons,spans


@torch.no_grad()
def packets(s,net,i,watch):
    lessons,spans=materials(i)
    tags=dict(lessons=pin(lessons),spans=pin(spans),order=pin(schedule(i)))
    result=[]
    for k in range(0,TOTAL,BATCH):
        if not k%(8*BATCH):watch()
        examples=lessons[k:k+BATCH]
        x,_,valid=s.lines([u[0]for u in examples])
        pack,earlier=views(net,x,valid)
        if not k:
            logits,address=net(x,valid)
            assert torch.equal(logits,pack[-1])and torch.equal(address,earlier)
        y=torch.tensor([v[1]for v in examples])
        assert (y==-1).sum()==100 and (y+1).bincount().min()>0
        target=torch.zeros_like(valid)
        for t,(b,e)in enumerate(spans[k:k+BATCH]):
            if b>=0:target[t,b:e]=True
        assert int(target.any(1).sum())==80 and not (target&~valid).any()
        result.append((*pack,y,target))
    tags["features"]=pin([fingerprint(u)for u in result])
    return result,tags
