"""One recurrent sensory trace. No timer input, branch identity or target."""
import torch
ARMS=("steady","change","leak","late","three","release")


def flow(net,x,a,start=None):
    if start is None:start=x.new_zeros((len(x[0]),25))
    if a not in ARMS:raise ValueError(a)
    core,prior,edge,age=start.split([7,16,1,1],-1)
    states=[]
    effort=[]
    # All six readers run their ordinary recurrent proposal on every tick.
    # The chosen sensory mechanism is fixed for the life of this trajectory.
    for q in x.unbind():
        delta=(q-prior).abs().amax(-1,keepdim=True).clamp(0,1)
        age=torch.where(delta>0,torch.zeros_like(age),(age+1.).clamp_max(3.))
        gain=torch.ones_like(edge)
        view=q
        if a=="change":gain=delta
        elif a=="leak":gain=.05+.95*delta
        elif a=="late":gain=edge
        elif a=="three":gain=age.lt(3).to(q.dtype)
        elif a=="release":
            rest=torch.zeros_like(q)
            rest[:,-1]=1.
            view=delta*q+(1.-delta)*rest
        proposal=net.flow(view[None],core)[1][0]
        core=torch.where(gain==1,proposal,core+gain*(proposal-core))
        states.append(torch.cat((core,q,delta,age),-1))
        effort.append(gain[:,0])
        edge,prior=delta,q
    state=torch.stack(states)
    return 12*state[...,:6],state,torch.stack(effort)
