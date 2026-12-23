"""PAGEKEEP. A continuing field and one protected response at the simulated desk.

Forward policy. The only new read is an internal numerical return on
arrival of a visible ordinary post. No old page, script or text replay.
"""
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagewire_cell as wire
import secondpost_cell as valve
from pagewire_cell import b,parent,shell,prior,VOCAB
from broadsheet_cell import (marker,receive,charge,colour,IDLE,quiet,initial,Live,ink)
from linehold_cell import during_contact,Fingers,locate,withdraw
from towline_cases import clauses

ARMS=("keep","local")
FIELD=VOCAB*(VOCAB+1)


class Sensory(wire.Sensory):
    def encode(self,line):
        if not line or len(clauses(line))>10:return None
        item=prior.Sensory.encode(self,line)
        if item is None:return None
        x,r,f=valve.encode([line],self.table)
        # Last three channels belong to the ongoing-contact interpreter.
        return item._replace(contacts=x[0].numpy(),lag=np.concatenate((
                    r[0].numpy(),f[0].numpy(),item.lag)))


class Spelling(wire.Spelling):
    def __init__(self,i,arm,letters):
        assert arm in ARMS
        super().__init__(i,"double",letters)
        self.condition=arm
        self.permission=valve.Valve()

    def gather(self,x,r,past=None):
        assert r.shape==(len(x),VOCAB+512+3)
        age,features,_=r.split((VOCAB,512,3),dim=1)
        fresh=self.net.hear(x)
        before=torch.zeros_like(fresh)if past is None else past[:,3:].reshape_as(fresh)
        if self.condition=="local":before=torch.zeros_like(before)
        g,_=self.permission(features,None)
        retained,view=valve.combine(before,fresh,g)
        # Stored evidence cannot open the word current on its own.
        pref=self.pref(torch.cat((fresh[:,0],age),1))
        vote=self.net.select(view,age)
        info=torch.cat((pref,torch.full_like(pref,2.),g[:,None],retained.flatten(1)),1)
        return info,vote.softmax(1)


def begin(policy,old,item):
    if old is None:return ink.begin(policy.clock,policy.readout,[item])
    assert item.pieces[0]==0
    raw,history=charge(policy.clock,old.author,item.pieces[1:])
    x=torch.from_numpy(item.contacts[None])
    r=torch.from_numpy(item.lag[None])
    features,memory=policy.readout.gather(x,r,old.detected)
    active=torch.ones(1,dtype=torch.bool)
    return ink.Activity(history,raw,features,memory,active.clone(),active,policy.readout.initial(1))


def on_post(policy,w,item):
    pen=policy.hand.initial()._replace(memory=w.pen.memory,phase=1)
    speech=begin(policy,w.speech,item)
    empty=Live(w.impression,speech,pen,-1,0,0,0,0,0,0)
    return policy.preview(empty)


@torch.no_grad()
def act(policy,rgb,s,age=0):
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
        else:w=on_post(policy,w,item)
    if live<0:
        # The marker and the focus rim disappeared. Hold every committed
        # language value and the learned hand memory until a real post.
        a,w=quiet(w,w.issue)
    elif w.speech is None:
        a,w=IDLE,w
    else:a,w=policy.tick(rgb,w,age)
    return a,s._replace(working=w),item


def tick(policy,rgb,s,age=0):
    command,after,item=act(policy,rgb,s,age)
    if not age and isinstance(policy.hand,Fingers)and after.declines>s.declines:
        button=locate(rgb)
        pen=s.working.pen
        if button is not None and button[1]and pen.phase>=2 and 0<=pen.next_key<95:
            assert item is not None and not command.any()
            # Same switching threshold as the earlier contact test, from
            # the model's observed permission. No held physical button.
            command=withdraw(policy.hand.pair,np.float32(button[1]),float(item.lag[-3]>.5))
    return command,after,item


def attach(companion,words,layer):
    sensor=companion.sensor
    companion.sensor=Sensory(sensor.old,sensor.tokenizer,sensor.control,words)
    companion.readout=layer.requires_grad_(False).eval()
    return companion


def encode(policy,pair,alphabet,i):
    assert type(policy.readout)is Spelling and type(policy.sensor)is Sensory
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
    layer=Spelling(i,condition,torch.from_numpy(data["relay_letters"]))
    tensors={k[6:]:torch.from_numpy(v)for k,v in data.items() if k.startswith("relay_")}
    assert all(torch.equal(tensors[k],x)for k,x in layer.named_buffers())
    layer.load_state_dict(tensors,strict=True)
    attach(live,words,layer)
    assert b.signatures(data)==b.signatures(encode(live,pair,alphabet,i))
    return live,pair,i,condition
