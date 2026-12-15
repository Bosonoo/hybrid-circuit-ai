"""Y1. Same coupled circuit. Parallel teacher forcing over reply words only.
No additional persistent variables, trainable matrices or inference hooks.
"""
from pathlib import Path
import argparse
import hashlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,Q
from project import Spoken
from train import setup
from pulse import count
from route_book import Travels,ANSWER,DEPTH,B
from alias_fit import batch
from direct_fit import Direct,motion,endpoint
from social_fit import (School,practice,fit,objective as old,multiplier,short_stream,feed,FROZEN)
from spatial_model import load,LayoutStream

STEPS = 14400
BLOCK = ("route","mix","route","chat","route","links","route","chat","route","mix")
FIXED = FROZEN+("layout.",)


class Games:
    def __init__(self,d,c,device,school=School):
        self.games = Travels(c)
        self.past = school(d,c,device,course=Direct)

    def sample(self,mode,j,seed,h):
        if mode!="route":
            return self.past.sample(mode,j+66020,seed,h)
        return batch(self.games,self.past.table,j,seed,h)


def pages(net,q,context,raw,hard):
    """Fused Relational and Spatial page updates, with hard layout choice.
    Keeping the earlier recall before layout writes matters on corrections.
    Check against the original online rule including both page writes.
    """
    n,t = q.shape[:2]
    editor = net.edit
    ids,wire,signal,form,plain,will,original = raw
    total = wire.sum(1)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()
    x = torch.cat((.22*context,total.tanh(),total.tanh()),1)
    z = editor.cells(x[:,None].expand(-1,2,-1).contiguous())[0][:,-1]
    a,b,key = editor.attend(ids,signal,form)
    update,match,mix,draw = editor.gates(z).split(1,1)
    letters = net.ink.letters(q.flatten(0,1)[...,2:].long()).flatten(-2)
    s = net.layout.sense(raw,letters,net.pos)
    choose = s.gate[:,:1]>0
    write = s.update*choose
    def ordered(v):
        return v.reshape(n,t,-1).unbind(1)
    page = a.new_zeros(n,key.shape[1],editor.h)
    saved = []
    for earlier,value,address,bias,slope,use,what,put in zip(
            *map(ordered,(a,b,key,update,match,choose,s.what,write))):
        direction = F.normalize(earlier,dim=-1,eps=.05)
        joint = (page @ direction[:,:,None]).squeeze(-1)
        strongest = (joint/page.norm(dim=-1).clamp_min(.7)).amax(1,keepdim=True)
        gate = torch.sigmoid(editor.commit*(2.*bias+10.*slope.tanh()*(strongest-.60)))
        changed = torch.lerp(page,value[:,None],(gate*address)[:,:,None])
        saved.append(changed.sum(1))
        page = torch.lerp(torch.where(use[:,:,None],page,changed),what[:,None],put[:,:,None])
    memory = editor.tune(torch.stack(saved,1).flatten(0,1))
    strength = (mix>0).float() if hard and not editor.continuous else mix.sigmoid()
    aim = torch.lerp(plain,memory,strength)
    call = torch.lerp(will,draw,strength)
    say = editor.talk(torch.cat((z,memory),1)).tanh()
    earlier = torch.lerp(original,say,strength)
    layout = net.ink.say(s.speech.tanh()).tanh()
    return aim,call,earlier,page,choose,layout,s.gate[:,1:]


def group(net,q,fixed,frames=None,index=None,hard=False,read=False,still=False):
    n,t = q.shape[:2]
    heard = short_stream(net,q,fixed)
    ids = q[...,0].long()
    wire = net.wires(ids).tanh()
    total = (wire.sum(-2)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()).tanh()
    h = heard.context.reshape(n,t,-1)
    z = net.command(torch.cat((.45*h,total,total),-1))[0].flatten(0,1)
    drive = net.to_hand(z)
    appearance = net.hand.sense(None,drive).appearance
    if index is not None:
        appearance = appearance.index_copy(0,index,net.hand.sense(frames,drive[index]).appearance)
    context = net.voice(heard.context,z,appearance)
    raw = net.original(q.flatten(0,1),context)
    aim,call,earlier,page,choose,layout,draw = pages(net,q,context,raw,hard)
    links = net.relations(wire,q,net.pos,heard.context[:,:net.widths[1]])
    voice = torch.where(choose,layout,torch.lerp(earlier,links.voice,links.amount))
    goal = None
    if index is not None:
        final = z[index]+links.amount[index]*(links.signal[index]-z[index])
        drive = net.to_hand(final)
        goal = net.hand.sense(frames,drive)
    turn = heard._replace(context=voice)
    if still:
        all_drive = net.to_hand(z+links.amount*(links.signal-z))
        return turn,goal,drive,all_drive
    if read:
        mark = torch.where(choose,draw>0,(call>0)&(links.amount<.5))
        return turn,goal,drive,page,links,mark
    return turn,goal,aim,call,links,page


def new_inputs(b):
    x,rgb,_,_,_ = b
    index = torch.arange(x.shape[1]-1,len(x)*x.shape[1],x.shape[1],device=x.device)
    return x,rgb,index


def objective(net,mode,b):
    if mode!="route":
        return old(net,mode,b,group)
    x,rgb,index = new_inputs(b)
    hand,act,velocity = b[2:]
    fixed = net.physical()
    turn,goal,drive,_,_,_ = group(net,x[:,:,:Q],fixed,rgb,index,read=True)
    target = x[:,:,Q:].flatten(0,1)
    logp = net.logprob(turn,target,fixed)
    nll = -(logp*target[...,0].ne(0)).sum(1).reshape(len(x),-1)
    stop,speed = motion(net,goal,hand,act,velocity)
    # Use all utterances and put extra weight on the last two. Reuse
    # H1R supervision at the demonstrated endpoint. No chosen route,
    # position, facing or action code is supplied as an extra target.
    return (.9*nll.mean()+1.2*nll[:,-2].mean()+.32*nll[:,-1].mean()+
            .47*stop+5.*speed+.72*endpoint(drive,rgb,hand,act))


def factors(key):
    if key.startswith("think."):
        return 5.5 if key.endswith((".pair",".logit_g",".rest")) else 1.28
    if key.startswith("command."):
        return 1.8 if key.endswith((".pair",".logit_g",".rest")) else .44
    return multiplier(key)*.72

def check_training(ds,c,device,source,loader=load,session=LayoutStream,test=objective):
    # No held wording, screen or history. Match the two algebraic
    # implementations on training batches without any parameter updates.
    for seed in (1,2,3):
        for i in (0,530,2140,5140,12900):
            a,screen,view,hand,_,_ = ds.games.draw(i,seed)
            assert a.shape[0]==B and 4<=a.shape[1]<=DEPTH+6
            assert view.all() and (screen.xy%2==1).all()
            code = {c.ids(s,True)[3]:k for k,s in enumerate(ANSWER)}
            y = np.array([code[v] for v in a[:,-2,Q+3]])
            assert (np.bincount(y)==B//3).all()
            assert np.array_equal(hand[:,-1],screen.goals(y))
    sizes = []
    for arm in "CG":
        net,prior = practice(arm+"1",c,device,source,loader,FIXED)
        sizes.append((count(net),sum(p.numel() for p in net.parameters())))
        for mode in ("chat","mix","links","route"):
            j = 5800
            h,g = [hashlib.blake2b() for _ in (0,1)]
            b = ds.sample(mode,j,1,h)
            ds.sample(mode,j,1,g)
            assert h.hexdigest()==g.hexdigest()
            loss = test(net,mode,b)
            assert loss.isfinite().all()
            loss.backward()
            with torch.inference_mode():
                system = session(net.eval(),c)
                x,rgb,index = new_inputs(b) if mode=="route" else feed(mode,b)
                q = x[:,:,:Q]
                t,eye,drive,page,r,mark = group(net,q,system.fixed,rgb,index,True,True)
                n,length = q.shape[:2]
                st = net.start(n)
                slots = torch.arange(n,device=device)
                image = {}
                if index is not None:
                    image = {i:j for j,i in enumerate(index.tolist())}
                empty = q.new_zeros(128*128,3,dtype=torch.float32)
                for j in range(length):
                    row = slots*length+j
                    active = [i*length+j for i in range(n)]
                    pixels = None
                    if any(k in image for k in active):
                        pixels = torch.stack([rgb[image[k]] if k in image else empty for k in active])
                    turn,obs = net.listen_once(q[:,j:j+1],st,pixels,system.fixed,system.command_fixed,
                                               system.ink_fixed,None,None,system.params,system.layout)
                    st = turn.state
                    for one,whole in ((turn.context,t.context),(turn.spelling,t.spelling)):
                        torch.testing.assert_close(one,whole[row],atol=.002,rtol=.001)
                    assert torch.equal(st.link.bool(),mark[row])
                    if pixels is not None:
                        key = [k for k in active if k in image]
                        torch.testing.assert_close(obs.point[[k//length for k in key]],
                                                   eye.point[[image[k] for k in key]],atol=.01,rtol=.001)
                for one,whole in zip((*st.links,st.page,st.voltage,st.matrix),
                                     (*r.links,page,t.state.voltage,t.state.matrix)):
                    torch.testing.assert_close(one,whole,atol=.003,rtol=.001)
                net.train()
            print(arm,mode,"equivalent online")
        for k,p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
            else:
                assert p.grad is None,k
        print(arm,sizes[-1],"gradient coverage checked")
    assert all(abs(a/b-1.)<.01 for a,b in zip(*sizes))
    if device=="cuda":
        print("Peak MB",round(torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--source",default="O1R")
    opt = ap.parse_args()
    setup(opt.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    examples = Games(d,c,opt.device)
    if opt.names==["check"]:
        check_training(examples,c,opt.device,opt.source)
    else:
        for name in opt.names:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,examples,opt.device,opt.source,STEPS,"Y1",load,factors,.00155,objective,BLOCK,FIXED)
