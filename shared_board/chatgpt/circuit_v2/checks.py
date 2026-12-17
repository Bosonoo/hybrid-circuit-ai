"""Integrity, legacy parity, silence, continuous gradients and input controls."""
import json
import time

import torch

import release
from release import HOME
from companion import Circuit
from contract import Observation, LINES, rest, propose, veto, apply, Output, Command, edge, detach


def plain(n, light=.5):
    pos=torch.full((n,2),63.)
    b=rest(pos)
    return Observation(torch.full((n,3,128,128),float(light)),b.cursor,b.displacement,
                       b.buttons,b.keys,torch.ones(n)*.02,torch.zeros(n),torch.ones(n).bool())


class Rehearse:
    dev="cpu"

    def __init__(self,model):
        self.model=model

    def run(self,x,st):
        s=torch.zeros(*x.shape,160)
        st,lg,_=self.model.core(s,st,x,torch.ones_like(x,dtype=torch.bool))
        return lg,st


def retention(model,seed):
    base=json.loads((HOME/"release.json").read_text())["fixtures"][seed-1]
    old=release.legacy()
    answers,_=old.say_on(Rehearse(model),base["questions"],model.initial(1).charges)
    return dict(seed=seed,same=sum(x==y for x,y in zip(answers,base["answers"])),
                correct=sum(x==y for x,y in zip(answers,base["wanted"])),answers=answers)


@torch.no_grad()
def silent(model,steps):
    old=release.legacy()
    st=model.initial(1)
    initial=Rehearse(model)
    _,q=old.say_on(initial,["My dog's name is Rex."],st.charges)
    prompt=["What is my dog's name?"]
    immediately=old.say_on(initial,prompt,q)[0]
    st=st._replace(charges=q)
    screen=plain(1)
    screen=screen._replace(fresh=torch.tensor([False]))
    b=rest(screen.cursor)
    drift=0.
    moves=0
    changed=0
    t0=time.perf_counter()
    for i in range(steps):
        y,st=model(screen,st)
        cmd=propose(y,b)
        moves+=int(cmd.move.any() or cmd.buttons.any() or cmd.keys.any() or cmd.wheel.any())
        drift=max(drift,float((st.charges.links-q.links).abs().max()),
                  float((st.charges.lkey-q.lkey).abs().max()))
        changed+=int(not torch.equal(st.charges.v2,q.v2))
    after=old.say_on(initial,prompt,st.charges)[0]
    return dict(ticks=steps,elapsed=time.perf_counter()-t0,drift=drift,violations=moves,
                active=changed,immediate=immediately,after=after,
                passed=drift==0 and moves==0 and immediately==after and changed==steps)


def checks(seed=1,steps=10000):
    torch.set_num_threads(1)
    torch.manual_seed(7231+seed)
    print("Checking release and retention",flush=True)
    release.verify()
    m=Circuit(seed).eval()
    result=dict(seed=seed,dimensions=m.dimensions(m.initial(1)),retention=retention(m,seed))
    x=torch.randint(65,(2,16))
    st=m.initial(2)
    a=st.charges
    old,_=m.core.cfb(x,a._asdict())
    q,y,_=m.core(torch.zeros(2,16,160),a,x,torch.ones_like(x,dtype=torch.bool))
    result["logit_delta"]=float((old-y).detach().abs().max())
    after,_,_=m.core(torch.zeros(2,1,160),q,x[:,:1]*0,torch.zeros_like(x[:,:1],dtype=torch.bool))
    result["invalid_holds"]=torch.equal(after.lkey,q.lkey) and torch.equal(after.links,q.links)
    optical=plain(2)
    optical.pixels[0,0,10:17,20:27]=.9
    optical.pixels[1,0,72:79,92:99]=.1
    first,state,pack=m.tick(optical,st)
    again,stale,_=m.tick(optical._replace(fresh=torch.zeros(2).bool()),state)
    result["locations"]=state.retina.centre.tolist()
    result["repeat_holds"]=torch.equal(state.retina.surface,stale.retina.surface)
    result["untrained_neutral"]=not bool(propose(first,rest(optical.cursor)).move.any())
    import world
    scene = world.make(601721, [world.COLD,world.COLD], "cpu", split="dev")
    labels_changed=scene._replace(target=scene.target.flip(0),width=scene.width+10.)
    inp=world.picture(scene,torch.zeros_like(scene.kind),b0:=rest(scene.start))
    other=world.picture(labels_changed,torch.zeros_like(scene.kind),b0)
    before,original=m(inp,st)
    compare,altered=m(other,st)
    from runtime import tensors
    result["hidden_invariant"]=all(torch.equal(v,w) for v,w in
        zip(tensors((before,original)),tensors((compare,altered)),strict=True))
    result["visible_moves_sensor"]=not torch.equal(original.retina.centre,
        m(inp._replace(pixels=inp.pixels.flip(0)),st)[1].retina.centre)
    # Ensure that a later tick sees a differentiable earlier electrical state.
    v=state.charges.v4
    g=torch.autograd.grad(again.drives.sum(),v)[0]
    result["across_tick_grad"]=float(g.abs().sum())
    b=rest(optical.cursor)
    command=Command(torch.ones(2).bool(),torch.ones(2,2),torch.ones(2,3),torch.ones(2,LINES),torch.ones(2))
    p=apply(b,command)
    z=apply(p,veto(command,torch.zeros(2).bool()))
    result["stop_releases"]=not bool(z.keys.any() or z.buttons.any() or z.displacement.any())
    result["thresholds"]=edge(torch.tensor([1.,0.,1.,0.]),torch.tensor([.35,.65,.55,.55])).tolist()
    print("Silence check",steps,flush=True)
    result["silence"]=silent(m,steps)
    result["passed"]=bool(result["silence"]["passed"] and result["retention"]["same"]==12
                and result["across_tick_grad"]>0 and result["invalid_holds"] and result["repeat_holds"]
                and result["hidden_invariant"] and result["visible_moves_sensor"]
                and result["stop_releases"] and result["thresholds"]==[0.,1.,1.,0.]
                and result["logit_delta"]<.001 and result["untrained_neutral"])
    name=HOME/f"checks_s{seed}_{steps}_{time.time_ns()}.json"
    name.write_text(json.dumps(result,indent=2)+"\n")
    print(name.name, result["passed"], result["silence"],flush=True)
    return result
