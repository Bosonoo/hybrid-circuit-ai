"""Cache only frozen electrical responses to practice screens."""
from typing import NamedTuple
import torch
from torch.nn import functional as F
from notepad_course import lessons,proof,codes,HISTORY
from notepad_cell import FIELD,STEPS,CHANNELS
from surpriser_cases import N,GROUP
from surpriser_cell import score_for,likelihood


class Course(NamedTuple):
    z:torch.Tensor
    base:torch.Tensor
    menu:torch.Tensor
    live:torch.Tensor
    target:torch.Tensor
    guide:torch.Tensor


@torch.no_grad()
def activity(module,data,n):
    recent=torch.zeros(n,HISTORY,FIELD)
    pred=torch.zeros(n,HISTORY,STEPS,CHANNELS)
    prior=torch.zeros(n,HISTORY,4)
    for j in range(0,n,24):
        ids=torch.arange(j,min(n,j+24))
        pulse,tag,valid,_,_=data.take(ids)
        lights=module.layers(pulse,tag.reshape(-1,2))
        slots=[x.reshape(*valid.shape,*x.shape[1:]) for x in lights]
        state=module.rest(len(ids))
        for t in range(valid.shape[1]):
            action,state=module.update(*(x[:,t] for x in slots),tag[:,t],state)
            recent[ids,t]=state.recent
            prior[ids,t]=action
            pred[ids,t]=state.read
            if t:
                assert not (valid[:,t]&~valid[:,t-1]).any()
        ref=module(pulse,tag,valid)
        assert torch.equal(ref.action[valid],prior[ids,:valid.shape[1]][valid])
        assert torch.equal(ref.spelling[valid],pred[ids,:valid.shape[1]][valid])
    return recent,pred,prior


@torch.no_grad()
def make(writer,atlas,history,answers):
    tape,record=lessons(writer,atlas,history)
    targets=torch.zeros(N,4,STEPS,dtype=torch.long)
    for j,group in enumerate(answers):
        for t,text in enumerate(group):
            code=[*writer.net.port.encode(codes(text)),3]
            assert len(code)<=STEPS and bool(writer.net.port.mask[code].all())
            targets[j,t,:len(code)]=torch.tensor(code)
    assert torch.equal(tape.answer[:N,0],targets[:,0])
    assert torch.equal(tape.answer[N:5*N,0],targets.flatten(0,1))
    assert (tape.kind[:6*N,1:]==-1).all() and (tape.kind[:5*N,0]==0).all()
    assert (tape.kind[5*N:6*N,0]==2).all()
    assert not tape.answer[5*N:6*N].any()
    recent,pred,prior=activity(writer.net.region,tape,len(history))
    data=Course(recent,pred,prior,tape.kind>=0,targets,tape.kind)
    return data,dict(tape=record,activity={k:proof(v) for k,v in data._asdict().items()})


def compute(net,tape,plan,held):
    unsaid,explicit,deny,old=plan
    index=torch.cat((unsaid//4,N+explicit,5*N+deny))
    memory=old+6*N
    target=tape.target.flatten(0,1)[torch.cat((unsaid,explicit))]
    mask=target>0
    transfer=index[:2*GROUP]
    original=tape.live[memory]
    zbefore=tape.z[memory][original]
    active=tape.z[transfer,0]
    # Keep lexical competition and permission parameters disjoint.
    m=net.menu(tape.z[index,0],tape.menu[index,0])
    moves=F.cross_entropy(m,tape.guide[index,0])
    earlier=net.menu(zbefore,tape.menu[memory][original])
    cost=(earlier-tape.menu[memory][original]).square().mean()
    prior,delta=net.at(torch.cat((active,zbefore)))
    voltage=tape.base[transfer,0,:,None,:]+delta[:len(active)]
    truth=score_for(voltage,target,net.alphabet,net.patterns)
    words=likelihood(prior[:len(active)],truth,mask,held)
    lexical=-((words*mask).sum(-1)/mask.sum(-1)).mean()
    preserve=delta[len(active):].square().mean()
    return lexical+.3*preserve,moves+.025*cost,(lexical,preserve,moves,cost)
