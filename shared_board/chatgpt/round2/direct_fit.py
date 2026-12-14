"""H1R. Extra credit at the demonstrated position. No change at inference."""
import argparse
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from alias_model import load
from alias_fit import fit,earlier,check
from direct_practice import Direct,ALIAS
from lessons import WORK,load_json,Q
from assemble import digest
from project import Spoken
from train import setup

STEPS = 9600


def begin(name,c,device,source):
    net,prev = load(name,c,device,source)
    assert prev["updates"]==6000 and prev["previous"]=="I1R"
    prev["model_hash"] = digest(net.state_dict())
    a,b,_ = net.relations.parts
    with torch.no_grad():
        proj = net.relations.output
        proj.weight[a:a+b].zero_()
        proj.bias[a:a+b].zero_()
    return net,prev


def currents(net,x,rgb,fixed):
    q = x[:,:,:Q]
    spoken,old,z,w = earlier(net,q,rgb,fixed)
    r = net.relations(w,q,net.pos,spoken.context[:,:net.widths[1]])
    used = torch.lerp(old,r.voice,r.amount)
    pos = slice(q.shape[1]-1,None,q.shape[1])
    final = z[pos]+r.amount[pos]*(r.signal[pos]-z[pos])
    return spoken._replace(context=used), net.to_hand(final), r.amount


def endpoint(drive,rgb,hand,move):
    # This is exactly the existing retinal point distribution. Use only
    # the pose on the last teacher tick, which has zero offset, for an
    # active reach. Equal scores on a target's other pixels are expected.
    sensitivity = 13.5+11.*(.25*drive[:,:3]).tanh()
    scores = (rgb @ sensitivity[:,:,None]).squeeze(-1)
    last = hand[:,-1].long()
    ix = last[:,1]*128+last[:,0]
    do = move.amax(1)
    nll = F.cross_entropy(scores,ix,reduction="none")
    return (nll*do).sum()/do.sum().clamp_min(1.)


def motion(net,goal,hand,act,velocity):
    m,v,_ = net.hand.step(goal,hand)
    hit = F.binary_cross_entropy_with_logits(m,act)
    move = ((v-velocity).square().mean(-1)*(1.+2./(1.+velocity.square().sum(-1)))).mean()/36.
    return hit,move


def objective(net,sample):
    x,rgb,hand,act,velocity = sample
    fixed = net.physical()
    turn,drive,amount = currents(net,x,rgb,fixed)
    target = x[:,:,Q:].flatten(0,1)
    nll = -(net.logprob(turn,target,fixed)*target[...,0].ne(0)).sum(1).reshape(len(x),-1)
    goal = net.hand.sense(rgb,drive)
    sharp = motion(net,goal,hand,act,velocity)
    # Also expose the movement cells to a weakened request, for a
    # useful gradient when a strongly held decision should change.
    soft = motion(net,goal._replace(request=(.20*drive[:,3:]).tanh()),hand,act,velocity)
    return torch.stack((.25*nll[:ALIAS,:-2].mean(),1.6*nll[:ALIAS,-2].mean(),
                        .8*nll[:ALIAS,-1].mean(),1.5*nll[ALIAS:].mean(),.45*amount.mean(),
                        1.5*sharp[0],18.*sharp[1],.65*soft[0],3.*soft[1],
                        2.0*endpoint(drive,rgb,hand,act)))


def verify(ds,table,c,device):
    import hashlib
    from alias_fit import ensemble,batch
    # The movement rows start at zero. Check gradients on a second
    # nonblank fixture as well as the original online equivalence test.
    check(ds,c,table,device,build=begin,source="H1",loss=objective)
    sample = batch(ds,table,8491,1,hashlib.blake2b())
    x,rgb,hand,act,_ = sample
    last = hand[:,-1].long()
    idx = last[:,1]*128+last[:,0]
    live = act.bool().any(-1)
    rows = torch.arange(len(x),device=device)
    assert (hand[:,-1][live]==last[live]).all() and (rgb[rows,idx][live].amax(-1)>.90).all()
    with torch.inference_mode():
        for a in "CG":
            net,meta = load(a+"1",c,device,"H1")
            params = net.physical()
            turn,drive,amt = currents(net,x,rgb,params)
            ref,sight,_ = ensemble(net,x[:,:,:Q],rgb,params)
            new = net.hand.sense(rgb,drive)
            assert torch.equal(turn.context,ref.context)
            assert all(torch.equal(i,j) for i,j in zip(new,sight))
    print("Terminal demonstration and unmodified voice and hand equations checked.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    if a.device=="cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    task = Direct(d,c)
    table = torch.tensor(c.points(),device=a.device)
    if a.names==["check"]:
        verify(task,table,c,a.device)
    else:
        for name in a.names:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,task,table,a.device,"H1",STEPS,"H1R",begin,objective,.00165)
