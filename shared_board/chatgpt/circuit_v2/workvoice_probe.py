"""WORKVOICE. The proposal path sees only registered body state and visible light.
Explicit interventions below are examiner controls, never a deployed policy.
"""
import torch
from hashlib import sha256
import shipmate_cell as actor
import shipmate_turn as lab
import homeport_cell as base
from homeport_cell import b,ink,older,charge,EXTRA
def seal(*values):
    h=sha256()
    for v in values:h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def see(net,t,ui,atlas):
    rgb=ui.frame()
    pane=lab.panel(atlas,ui)
    assert older.marker(rgb) and not t.person.core.previous
    w=t.person.core.working
    text=older.observe(net.sensor.old,rgb,w.impression)
    post=net.sensor.encode(text)
    assert post is not None
    decision,device=actor.decide(net,post,text,t.person.words)
    return w,pane,post,decision,device


def hear(net,w,post):
    """Separate the contact currents already used by the one joined model."""
    layer=net.readout
    clock=net.clock
    assert clock.net.style=="off"
    old=w.speech
    pieces=post.pieces
    assert pieces[0]==0 and pieces[-2:]==[3,2]
    if old is None:_,prior=clock.advance([pieces[:-1]])
    else:_,prior=charge(clock,old.author,pieces[1:-1])
    prior=prior.clone()
    previous=None if old is None else old.detected
    pulse,d,vote=base.sense(layer,clock.net,prior,previous,post)
    x=torch.from_numpy(post.contacts[None])
    now=layer.net.hear(x)
    earlier=torch.zeros_like(now)if previous is None else previous[:,3:older.ORIGINAL].view_as(now)
    g=d[:,2]
    mass=prior[:,b.RANK]
    field=(earlier/mass.clamp_min(1.e-6)[:,None,None]).clamp(-16.,16.)
    _,view=b.post.combine(field,now,g)
    signal=b.channels(layer.net,b.propagate(layer.net,view))
    reading,levels=clock.net.roles.read(signal)
    assert torch.equal(clock.net.roles.next(reading,prior[:,:b.RANK]),pulse[:,:b.RANK])
    assert levels.shape==(1,3,132)and levels.isfinite().all()
    return prior,pulse,d,vote,levels


def lead(net,w,post,pane,hearing,role,active):
    """Change only the 48 values before the author forms the first proposal."""
    prior,pulse,d,vote,levels=hearing
    assert role.shape==(1,b.RANK)
    history=torch.cat((role,pulse[:,b.RANK:],prior[:,EXTRA:]),1)
    assert net.clock.net.style=="off"
    net.clock.net.style="normal"if active else "off"
    try:
        raw,history=charge(net.clock,history,[post.pieces[-1]])
    finally:net.clock.net.style="off"
    switch=torch.ones(1,dtype=torch.bool)
    inc=ink.Activity(history[:,EXTRA:],raw,d,vote,switch.clone(),switch,net.readout.initial(1))
    response=older.collect(net,pane,w.impression,inc,post,w.speech)
    z=response._replace(author=history)
    if not active:
        real=base.welcome(net,w,post,pane)
        assert all(torch.equal(s,v)for s,v in zip(z,real,strict=True))
    return z


def generate(net,speech,active):
    """Echo each of this branch's proposals immediately. No reference or target."""
    assert net.clock.net.style=="off"
    net.clock.net.style="normal"if active else "off"
    q=[]
    logits=[]
    veto=0
    try:
        while speech.alive.any()and len(q)<192:
            currents,_,_=net.readout.currents(speech.output,speech.detected,speech.evidence,
                                               speech.onset,speech.pending)
            z,route,unsafe,_=ink.propose(net.readout,speech,net.mask)
            assert torch.isfinite(currents).all()and int(z[0])==int(currents.masked_fill(~net.mask,-torch.inf).argmax(-1)[0])
            logits.append(currents.clone())
            q.append(int(z[0]))
            veto+=int(unsafe[0])
            speech=ink.advance(net.clock,net.readout,speech,z,route)
    finally:net.clock.net.style="off"
    assert q
    return dict(ids=q,veto=veto,first=seal(logits[0]),history=seal(*logits),last=seal(*speech))


def reask(net,where,atlas,cfg,question):
    t,p=lab.recover(where,atlas)
    t,p=lab.between(net,t,p,atlas,cfg,question)
    w,pane,post,decision,_=see(net,t,p,atlas)
    s=base.welcome(net,w,post,pane)
    move=int(decision.argmax())
    state=actor.consider(net,t,w._replace(speech=s),actor.c.centres(p.frame())) if move==1 else t
    # A deferred decision to turn a page is not credited as immediate answering.
    turn=int(move==1 and state.desire>.5)
    val=generate(net,s,False)
    return dict(mode=move,turn=turn,active=int(move==1 and not turn),heard=lab.w.stamp(post.pieces),
                actual=int(ink.equal(post,net.sensor.encode(question))),**val)
