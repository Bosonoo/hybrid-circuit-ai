"""One learned read current. Neither the proposed text nor any file is fed back to it."""
import re
import torch
from sidelight_lessons import CANDIDATES,COST,encode

FEATURES=("capital","spaced","lower","upper","space","mark","stop","peak","margin",
          "entropy","concentration","lead","uncertain","competing")
RIDGE=1.
GAIN=10.


def projection(reader,mask):
    columns=[]
    for q in range(4096):
        w=reader.decode([q]) if q>=8 and mask[q] else ""
        upper=bool(re.match(" [A-Z]",w))
        columns.append([upper,w.startswith(" "),bool(re.match(" [a-z]",w)),
                        bool(re.match("[A-Z]",w)),w==" ",bool(re.match("[.,!?]",w)),q==3])
    return torch.tensor(columns,dtype=torch.float64)


def signals(logits,mask,rails):
    a=logits.double().masked_fill(~mask,-torch.inf).softmax(-1)
    first,next_=a.topk(2).values.unbind(1)
    e=-(a*a.clamp_min(1.e-40).log()).sum(-1)
    broad=a.matmul(rails)
    part=a*rails[:,0]
    lead=part.amax(1)
    mixed=broad[:,0]-lead
    feats=torch.stack([first,first-next_,e,a.square().sum(-1),lead,broad[:,0]*(1.-first),mixed],1)
    x=torch.cat((broad,feats),1)
    assert x.shape[1]==len(FEATURES)
    return x,a


def calibration(r,mask,rails,lessons):
    data=[]
    for j in range(0,len(lessons),6):
        group=lessons[j:j+6]
        ids=[encode(r,x) for x in group]
        span=max(len(t[0]) for t in ids)
        tokens=torch.tensor([v[0]+[3]*(span-len(v[0])) for v in ids])
        logits,_=r.net(tokens)
        assert logits.shape==(len(ids),span,4096)
        for rec,z,(seq,start,good,desired) in zip(group,logits,ids,strict=True):
            x,prob=signals(z[start:len(seq)],mask,rails)
            assert (good>=0)==bool(rec["target"])
            b=torch.zeros(len(x),dtype=torch.float64)
            if good>=0:
                b[good]=1.-prob[good,desired]
            data.append((x,b,good))
    return data


def fit(data):
    """L2 logistic fit to fractional supervision. Unpenalised constant, fixed full-batch steps."""
    x=torch.cat([d[0] for d in data])
    y=torch.cat([d[1] for d in data])
    assert (y>=0.).all() and (y<=1.).all() and y.sum()>0
    mean=x.mean(0)
    std=x.std(0,unbiased=False).clamp_min(.001)
    v=torch.cat([(x-mean)/std,torch.ones_like(y)[:,None]],1)
    loss=lambda t:(torch.nn.functional.softplus(v.matmul(t))-y*v.matmul(t)).sum()+RIDGE*.5*t[:-1].square().sum()
    eye=torch.eye(v.shape[1],dtype=x.dtype)*RIDGE
    eye[-1,-1]=0.
    beta=torch.zeros(v.shape[1],dtype=x.dtype)
    beta[-1]=y.mean().logit()
    for _ in range(24):
        p=v.matmul(beta).sigmoid()
        grad=v.T.matmul(p-y)+eye.matmul(beta)
        if float(grad.abs().max())<1.e-8:
            break
        h=v.T.matmul(v*(p*(1.-p))[:,None])+eye
        change=torch.linalg.solve(h,grad)
        value=loss(beta)
        for k in range(25):
            attempt=beta-change*(.5**k)
            if loss(attempt)<=value+1.e-10:
                beta=attempt
                break
        else:
            raise ArithmeticError("calibration")
    w=beta[:-1]/std
    assert torch.isfinite(w).all()
    return [*w.tolist(),float(beta[-1]-w.dot(mean))]


def strength(x,w):
    assert len(w)==x.shape[1]+1
    y=(x.matmul(x.new_tensor(w[:-1]))+w[-1]).sigmoid()
    assert torch.isfinite(y).all()
    return y


def schedule(data,w):
    return [(strength(x,w),y,n) for x,y,n in data]


def measure(table,bound):
    value=0.
    score=dict(passages=len(table),opportunities=0,possible=0,hit=0,false=0,idle=0,miss=0)
    for p,y,n in table:
        score["opportunities"]+=len(p)
        score["possible"]+=int(n>=0)
        ok=torch.nonzero(p>bound).flatten()
        if not len(ok):
            score["idle"]+=1
        elif int(ok[0])==n:
            score["hit"]+=1
            value+=float(y[n])
        else:
            score["false"]+=1
            value-=COST
    score["miss"]=score["possible"]-score["hit"]
    score.update(utility=value,gate=int(score["hit"]*2>=score["possible"] and score["false"]<=2))
    assert score["hit"]+score["false"]+score["idle"]==score["passages"]
    return score


def tune(table):
    # Prefer fewer false openings, then the more conservative threshold.
    results=[(v,measure(table,v)) for v in CANDIDATES]
    return max(results,key=lambda pair:(pair[1]["utility"],-pair[1]["false"],pair[0]))[0]
