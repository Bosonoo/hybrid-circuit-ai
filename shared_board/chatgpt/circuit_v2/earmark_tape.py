"""Frozen practice responses only. Never give future targets to earlier steps."""
from typing import NamedTuple
import torch
from earmark_cases import N,GROUP
from notepad_course import lessons,proof
from surpriser_tape import activity
from surpriser_cell import STEPS,score_for,likelihood


class Course(NamedTuple):
    recent:torch.Tensor
    post:torch.Tensor
    prior:torch.Tensor
    forecasts:torch.Tensor
    second:torch.Tensor
    goal:torch.Tensor


def terminal(change,past,z,x):
    """Value of the actual path strengths after each supplied earlier output including stop."""
    prior,delta=change.at(z)
    scores=score_for(past[:,:,None]+delta,x,change.alphabet,change.patterns)
    assert (x==3).sum().item()==len(x) and (x>0).sum().item()==((x==3).long().argmax(-1)+1).sum().item()
    current=prior
    for j in range(STEPS):
        new=(current+scores[:,j]).log_softmax(-1)
        current=torch.where(x[:,j:j+1].ne(0),new,current)
    return prior,current


@torch.no_grad()
def make(writer,atlas,history):
    tape,record=lessons(writer,atlas,history)
    assert len(history)==6*N and (tape.kind[:,0]==0).all()
    assert (tape.kind[:,1]>=0).all() and (tape.kind[:,2:]==-1).all()
    assert (tape.kind[4*N:5*N,1]==1).all()
    assert (tape.kind[:4*N,1]==0).all() and (tape.kind[5*N:,1]==0).all()
    recent,pred,menu=activity(writer.net.region,tape,len(history))
    change=writer.net.change
    prior,post=terminal(change,pred[:,0],recent[:,0],tape.answer[:,0])
    base,delta=change.at(recent[:,1])
    forecasts=pred[:,1,:,None]+delta
    data=Course(recent[:,1],post,prior,forecasts,base,tape.answer[:,1])
    # All input screens for one opening quartet have identical text. The
    # renderer and padding order could introduce small floating differences.
    p=prior[:4*N].unflatten(0,(N,4))
    deviation=float((p-p[:,:1]).abs().max())
    assert torch.isfinite(post).all()
    return data,dict(tape=record,prior_deviation=deviation,
        activity={k:proof(v.contiguous()) for k,v in data._asdict().items()})


def compute(net,change,tape,index,linked):
    goal=tape.goal[index]
    present=goal.ne(0)
    signal=(tape.post if linked else tape.prior)[index]
    shift=net(tape.recent[index],signal)
    z=shift[:,:,None]+tape.forecasts[index]
    cost=score_for(z,goal,change.alphabet,change.patterns)
    exact=likelihood(tape.second[index],cost,present,True)
    loss=-(exact*present).sum(1)/present.sum(1)
    return loss.mean(),(loss[:4*GROUP].mean(),loss[4*GROUP:5*GROUP].mean(),loss[5*GROUP:].mean(),
                        shift.square().mean())
