"""PAGETURN. A visual return inside the continuous PAGEKEEP circuit.

The second pane is light only. No labels, examiner choice or strings
can enter this policy. Motor activity and echoes follow the same path.
"""
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagekeep_cell as base
from pagekeep_cell import (marker,colour,quiet,IDLE,receive,begin,Live,Fingers,locate,withdraw,
                         during_contact,initial,ink,FIELD,VOCAB,b,parent,shell,prior,attach,Sensory)
import sourceview_cell as lens
from foldoutr_cell import observe

ARMS=("scan","shut")
ORIGINAL=FIELD+3
MORE=5
MASS=lens.WORDS*lens.WIDE
STOP=MASS+lens.WORDS
assert STOP<=MORE*VOCAB
LABELS=("earlier","intent","risk","mode","offered","visible","strength","length","where")


class Return(base.Spelling):
    """Deposit one competitive spelling trace, faded by the generated pieces."""
    def __init__(self,i,letters,mode):
        super().__init__(i,"keep",letters)
        assert mode in ARMS
        self.mode=mode
        self.selector=lens.make(i,"bounded")
        self.position=lens.make(i,"inspect")

    def gather(self,x,r,past=None):
        return super().gather(x,r,None if past is None else past[:,:ORIGINAL])

    def initial(self,n):
        return self.matrix.new_zeros(n,self.width-1+MORE,1,VOCAB)

    def currents(self,raw,optic,choice,first,tails):
        weak=tails[:,-MORE:].flatten(1)
        voltage,allowed,active=super().currents(raw,optic,choice,first,tails[:,:-MORE])
        ids=weak[:,:MASS].long().reshape(-1,lens.WORDS,lens.WIDE)
        mass=weak[:,MASS:STOP]
        v=ids[:,:,0]
        if torch.any(mass>0):
            voltage=voltage.scatter_add(1,v.clamp_min(0),20.*mass*v.ge(0))
        return voltage,allowed,(active,ids,mass)

    def commit(self,token,active):
        old,ids,mass=active
        roll=super().commit(token,old)
        new=mass*ids[:,:,0].eq(token[:,None])
        slot=roll.new_zeros((len(token),MORE*VOCAB))
        u=slot[:,:MASS].view_as(ids)
        u[:,:,:-1]=ids[:,:,1:]
        u[:,:,-1]=-1
        slot[:,MASS:STOP]=new
        return torch.cat((roll,slot.view(len(token),MORE,1,VOCAB)),1)


def collect(policy,pane,pair,speech,item):
    layer=policy.readout
    x=lens.preview(policy.clock.net.interaction.cols,item,speech)
    score,risk=layer.selector(x)
    intent=int(score.argmax(1))
    doubt=float(risk.sigmoid())
    mode=lens.decide(intent,doubt,0.,"risk")
    route=speech.detected
    assert route.shape==(1,ORIGINAL)
    start=float(route[0,0])
    design=route.clone()
    if mode!=1:design[:,0]=0.
    tracks=speech.pending.clone()
    peak=length=seen=0
    where=-1
    offered=int(mode==2 and layer.mode=="scan")
    if offered:
        # A panel can be empty or unreadable. Only perceived letters
        # determine the spelling current, even when the output was wrong.
        assert pane is not None and pane.shape==(450,800,3)and pane.dtype==np.uint8
        observed=observe(policy.sensor.old,pane,pair)or ""
        seen=int(bool(observed))
        length=len(observed)
        reading=lens.look(layer.position,policy.sensor.tokenizer,observed)
        packed=tracks[0,-MORE:].view(-1)
        packed[:MASS]=reading.tokens.flatten()
        packed[MASS:STOP]=reading.mass
        peak=float(reading.mass.max())
        if peak:where=int(reading.mass.argmax())
    stats=design.new_tensor([[start,intent,doubt,mode,offered,seen,peak,length,where]])
    assert stats.shape[1]==len(LABELS)
    return speech._replace(pending=tracks,detected=torch.cat((design,stats),1))


def on_post(policy,w,item,pane):
    pen=policy.hand.initial()._replace(memory=w.pen.memory,phase=1)
    entered=begin(policy,w.speech,item)
    speech=collect(policy,pane,w.impression,entered,item)
    return policy.preview(Live(w.impression,speech,pen,-1,0,0,0,0,0,0))


@torch.no_grad()
def act(policy,rgb,s,age=0,pane=None):
    w=s.working
    s=s._replace(elapsed=s.elapsed+1)
    if age or rgb.shape!=(450,800,3)or rgb.dtype!=np.uint8:
        a,w=quiet(w,41)
        return a,s._replace(working=w),None
    current=int(marker(rgb))
    edge=current and not s.previous
    s=s._replace(previous=current)
    item=None
    live=colour(rgb)
    if edge:
        during=live==1
        item=receive(policy,rgb,w.impression,during)
        s=s._replace(arrivals=s.arrivals+1,understood=s.understood+int(item is not None),
                     cuts=s.cuts+int(during))
        if item is None or live<0 or (during and w.speech is None):
            a,w=quiet(w,42)
            return a,s._replace(working=w),item
        if during:
            w,declined=during_contact(policy,w,item)
            s=s._replace(declines=s.declines+declined)
        else:w=on_post(policy,w,item,pane)
    if live<0:
        # The marker and the focus rim disappeared. Hold every committed
        # language value and the learned hand memory until a real post.
        a,w=quiet(w,w.issue)
    elif w.speech is None:
        a,w=IDLE,w
    else:a,w=policy.tick(rgb,w,age)
    return a,s._replace(working=w),item


def tick(policy,rgb,s,age=0,pane=None):
    command,after,item=act(policy,rgb,s,age,pane)
    if not age and isinstance(policy.hand,Fingers)and after.declines>s.declines:
        button=locate(rgb)
        pen=s.working.pen
        if button is not None and button[1]and pen.phase>=2 and 0<=pen.next_key<95:
            assert item is not None and not command.any()
            # Same switching threshold as the earlier contact test, from
            # the model's observed permission. No held physical button.
            command=withdraw(policy.hand.pair,np.float32(button[1]),float(item.lag[-3]>.5))
    return command,after,item



def encode(policy,pair,alphabet,i):
    assert type(policy.readout)is Return and type(policy.sensor)is Sensory
    assert parent.branch(policy.clock.net)=="linked"
    front=policy.sensor
    view=prior.compose(policy.clock.net,front.control,policy.hand,front.old,alphabet,policy.mask)
    values=parent.encode(view,pair,alphabet,i,"linked")
    words=list(front.table)
    values["lexicon"]=np.frombuffer(json.dumps(words,separators=(",",":")).encode(),np.uint8)
    for name,t in policy.readout.state_dict().items():
        values["relay_"+name]=t.detach().cpu().numpy()
    assert all(v.dtype.kind in "biuf" for v in values.values())
    assert isinstance(policy.hand,Fingers)
    values["lift"]=policy.hand.pair
    for k,z in policy.hand.volts.items():values["brake_"+k]=z
    assert all(v.dtype.kind in "biuf" for v in values.values())
    return values


def describe(policy,pair):
    result=parent.describe(policy,pair)
    layer=policy.readout
    size=lambda net:sum(q.numel()for q in net.parameters())
    result.update(links=size(layer.net),stop=size(layer.stop),switch=size(layer.pref),
          temporary=layer.net.size,retained=2+VOCAB+layer.initial(1).numel(),
          wires=sum(z.numel()for z in layer.buffers()),vocabulary=VOCAB)
    assert result["links"]==21353 and result["switch"]==263 and result["stop"]==313
    result.update(valve=size(layer.permission),kept=1+FIELD,brake=policy.hand.pair.size+sum(x.size for x in policy.hand.volts.values()))
    result["retained"]-=MORE*VOCAB
    result.update(selector=layer.selector.count,position=layer.position.count,
                  added_state=MORE*VOCAB+len(LABELS))
    assert result["valve"]==4627 and result["brake"]==279
    return result


def load(file,seal,condition):
    if b.sha(file)!=seal:raise ValueError("wrong bundle")
    with np.load(file,allow_pickle=False)as z:
        assert len(z.files)==len(set(z.files))
        data=dict(z)
    hdr=json.loads(data["metadata"].tobytes())
    a,i=hdr["arm"],hdr["seed"]
    assert a=="linked" and condition in ARMS and i in (1,2,3)and hdr["revision"]==1
    author=shell(i,a,torch.from_numpy(data["author_interaction.cols"]))
    interrupt=b.onset(i,"rc")
    for role,net in (("author",author),("intake",interrupt)):
        state={k[len(role)+1:]:torch.from_numpy(v)for k,v in data.items() if k.startswith(role+"_")}
        net.load_state_dict(state,strict=True)
    pen=b.Hand.__new__(b.Hand)
    pen.p={k[6:]:v for k,v in data.items()if k.startswith("motor_")}
    pen.w=data["eye"]
    pen.kind="rc"
    pen.clock=False
    pen=Fingers(pen,data["lift"],{k[6:]:v for k,v in data.items()if k.startswith("brake_")})
    alphabet=data["alphabet"].tobytes()
    pair=b.Pair(data["calibration"],data["examples"])
    live=prior.compose(author,interrupt,pen,pen.w,alphabet,torch.from_numpy(data["legal"]))
    words=json.loads(data["lexicon"].tobytes())
    layer=Return(i,torch.from_numpy(data["relay_letters"]),condition)
    tensors={k[6:]:torch.from_numpy(v)for k,v in data.items() if k.startswith("relay_")}
    assert all(torch.equal(tensors[k],x)for k,x in layer.named_buffers())
    layer.load_state_dict(tensors,strict=True)
    attach(live,words,layer)
    assert b.signatures(data)==b.signatures(encode(live,pair,alphabet,i))
    return live,pair,i,condition
