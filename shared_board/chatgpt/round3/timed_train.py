"""R3FR. Same character practice as R3F, extended to 1,500 steps."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from feedback_current import TeacherStream
from feedback_train import Lesson
from feedback_data import BATCH, WINDOW, pack
from timed_current import (Currents, Timed, restore, accent, route, checksum, HOME, OUT, CODE,
                           Pulse, SPEECH, ABC, Scoped, DIM)
from route_train import encode
from long_visit import weights, prompt
from gesture_train import save
from timed_words import size

UPDATES=1500


@torch.no_grad()
def material(seed,selector,steps,dev):
    # Calculate indices in parallel using the same old-letter newline
    # convention as Timed.step. Parity is checked incrementally below.
    data, stamp, log=pack(seed,steps,"cpu")
    code,goal,fresh,index,lines=[torch.stack(v) for v in zip(*data)]
    ids=lines.flatten(0,1)
    outputs=[]
    for group in ids.split(256):
        q=group.to(dev)
        outputs.append(torch.stack((selector(q).argmax(-1),accent(q),q.ne(0).sum(1)),1).cpu())
    value=torch.cat(outputs)
    row=index+lines.shape[1]*torch.arange(steps)[:,None,None]
    terminal,change,length=value[row].flatten(0,1).unbind(-1)
    x=code.flatten(0,1)
    t=torch.arange(len(x))[:,None]
    blank=x.eq(0).int()
    old=blank.cumsum(0)-blank
    initial=(t==0) | ((old%2==0)&F.pad(blank[:-1].bool(),(0,0,1,0),value=False))
    offset=t-torch.where(initial,t,0).cummax(0).values
    voice=(old%2==1)|x.eq(0)
    assert torch.equal(voice,offset.ge(length+3))
    assert (x[initial]==ABC["Q"]).all()
    assert (initial | ~fresh.flatten(0,1)).all()
    sequence=route(terminal,change,offset,voice).reshape_as(code)
    log["assignment"]=hashlib.blake2b(sequence.numpy().tobytes(),digest_size=16).hexdigest()
    log["ticks_by_drive"]=torch.bincount(sequence.flatten(),minlength=35).tolist()
    if steps<=16:
        # Independent online timing. Only read the current input.
        tick=torch.zeros(BATCH,dtype=torch.long)
        for j,letter in enumerate(x):
            tick=torch.where(initial[j],0,tick)
            active=tick.ge(SPEECH) | letter.eq(0)
            which=route(terminal[j],change[j],tick,active)
            assert torch.equal(which,sequence.flatten(0,1)[j])
            tick=torch.where(active,SPEECH,tick+1)
    return list(zip(*(x.to(dev) for x in (code,goal,fresh,sequence)),strict=True)),stamp,log


class TimedLesson(Lesson):
    def differentiate(self):
        self.opt.zero_grad(set_to_none=True)
        x,y,fresh,index=self.buffer
        active=self.mod().index_select(0,index.flatten()).view(WINDOW,BATCH,-1)
        state=self.state
        logits=[]
        for code,current,reset in zip(x.unbind(),active.unbind(),fresh.unbind(),strict=True):
            state=tuple(torch.where(reset[:,None],a,b) for a,b in zip(self.start,state,strict=True))
            out,state,_=self.base.step(Pulse(code,current),state)
            logits.append(out)
        self.next_state=tuple(x.detach() for x in state)
        z=torch.stack(logits)
        loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        loss.backward()
        self.loss=loss.detach()
        self.norm=torch.nn.utils.clip_grad_norm_(self.mod.parameters(),1.)
        self.track=torch.stack((self.loss.detach(), self.norm,
                   (z.detach().argmax(-1)==y).sum(),y.ge(0).sum()))

    def update(self,part,step):
        result=super().run(part,step,False)
        self.opt.param_groups[0]["lr"]=.003*(.1+.45*(1+math.cos(math.pi*(step-1)/(UPDATES-1))))
        self.opt.step()
        for dst,src in zip(self.state,self.next_state,strict=True):
            dst.copy_(src)
        return result.clone()


@torch.inference_mode()
def parity(src,selector,mod,dev):
    base=Scoped(src,dev,selector)
    net=Timed(src,dev,selector,mod)
    left,right=base.initial(2),net.initial(2)
    idx=torch.arange(2,device=dev)
    for q in ("My dog's name is Rex.", "I have two pens.", "What did I name my dog?"):
        ids=encode([q,q],dev)
        base.message(left,idx,ids)
        net.message(right,idx,ids)
        for x in prompt(q)+[ABC["H"],0,0]:
            code=torch.full((2,),x,device=dev)
            z,left,_=base.step(code,left)
            w,right,_=net.step(code,right)
            assert torch.equal(z,w)
        assert all(torch.equal(x,y) for x,y in zip(left,right[:12],strict=True))
    assert torch.equal(accent(encode(["It is Lilly.","No, I know.","Hi.","A b."], dev)),
                       torch.tensor([9,128,128,128],device=dev))
    print("zero current, online timing and state parity passed",flush=True)


def run(tag,dev,smoke=False,laptop=False):
    seed=int(tag[-1])
    start=int(time.time())
    selector=restore(tag,dev)
    fixed=checksum(selector)
    mod=Currents().to(dev)
    before=checksum(mod)
    count=16 if smoke else UPDATES
    all_data,stamp,stats=material(seed,selector,count,dev)
    src=weights(seed)
    body=TeacherStream(src,dev)
    if smoke:
        parity(src,selector,mod,dev)
    plan=TimedLesson(mod,body,all_data[0],dev=="cuda")
    if smoke and dev=="cuda":
        track=plan.run(all_data[0],1,False).clone()
        captured=[track,mod.raw.grad.clone(),*[x.clone() for x in plan.next_state]]
        eager=TimedLesson(mod,body,all_data[0],False)
        eager.run(all_data[0],1,False)
        compare=[eager.track,mod.raw.grad,*eager.next_state]
        diff=max(float((a-b).abs().max()) for a,b in zip(captured,compare,strict=True))
        print("eager and captured maximum difference",diff,flush=True)
        assert diff<1.e-4
        mod.raw.grad=plan.stable_grads[0]
    curve,span=[],[]
    for j,part in enumerate(all_data,1):
        span.append(plan.update(part,j))
        if j==1 or j%25==0 or j==count:
            values=torch.stack(span).cpu()
            assert torch.isfinite(values).all()
            ce,norm=values[:,:2].mean(0).tolist()
            good,n=[int(x) for x in values[:,2:].sum(0)]
            curve.append(dict(at=j,n=len(span),ce=ce,grad=norm,right=good,targets=n))
            if j==1 or j%100==0 or j==count:
                print(tag,j,round(ce,6),good,n,int(time.time())-start,flush=True)
            if laptop:
                from local_cooling import cool
                cool()
            span=[]
    after=checksum(mod)
    assert before!=after and fixed==checksum(selector)
    if not smoke:
        place=HOME/CODE
        place.mkdir(parents=True,exist_ok=True)
        torch.save(mod.cpu().state_dict(),place/(tag+".pt"))
        save(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,updates=count,selector=fixed,initial=before,final=after,
            training=stamp,stats=stats,curve=curve,parameters=size(mod)+size(selector),offsets=size(mod),
            settings=dict(lr=.003,low=.0003,decay=.0001,clip=1.,batch=BATCH,window=WINDOW,
                          tf32=dev=="cuda",stimulus=DIM),started=start,ended=int(time.time())))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tags",nargs="+")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--laptop",action="store_true")
    opt=cli.parse_args()
    torch.set_num_threads(1)
    if opt.device=="cuda":
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
    for tag in opt.tags:
        assert tag in {f+s for f in "CG" for s in "123"}
        run(tag,opt.device,opt.smoke,opt.laptop)
