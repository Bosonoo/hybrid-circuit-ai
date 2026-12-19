"""Apply real simulated US key levels to a fixed marked text surface.

This is a test world. References enter only the final scorer. There is
no OS access and no submitted message.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from typing import NamedTuple

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import contract as io
import checkpoint
import release
import keyworld
from book_stream import digest
from typeset import Typeset,shape_signs
from desk_words import development


class World(NamedTuple):
    sheet:tuple
    body:io.Body
    last:torch.Tensor
    echoes:torch.Tensor
    total:torch.Tensor
    attempted:torch.Tensor
    old:torch.Tensor
    step:torch.Tensor


class Device(keyworld.Deck):
    def __init__(self,device,n):
        super().__init__(device)
        mark,stop=shape_signs()
        self.owner=mark.to(device)
        self.faces=torch.cat((self.atlas,stop.to(device)[None,None].expand(6,1,16,8)),1)
        self.n=n
        self.rows=torch.arange(n,device=device)
        self.dark=torch.where(self.rows%2==0,.12,.88)
        self.light=torch.where(self.rows%2==0,.70,-.70)
        self.font=self.rows//2%2

    def render(self,qs,mode):
        if not all(0<len(q)<=95 and q.isascii() and q.isprintable() for q in qs):
            raise ValueError("question not supported by test page")
        cells=self.rows.new_tensor([[ord(c)-32 for c in q]+[95]+[0]*(95-len(q)) for q in qs])
        sheet=self.dark[:,None,None].expand(-1,128,128).clone()
        contrast=self.light[:,None,None]
        if mode!="missing":
            sheet[:,:8,16:24]+=self.owner*contrast
        sheet[:,:8,:8]+=(self.caret if mode!="wrong" else self.cross)*contrast
        chars=self.faces[self.font[:,None],cells]
        block=chars.view(-1,6,16,16,8).transpose(2,3).reshape(-1,96,128)
        sheet[:,16:112,:]+=block*contrast
        if mode=="swap":
            sheet[:,16:112,:]=block.roll(1,0)*contrast+self.dark[:,None,None]
        return sheet,cells

    def reset(self,net,prev=None):
        n=self.n
        z=torch.zeros_like(self.rows)
        base=net.start_sheet(n) if prev is None else prev.sheet
        body=io.rest(torch.stack((z+110,z+9),1).float()) if prev is None else prev.body
        return World(base,body,self.dark[:,None,None].expand(-1,128,128).clone(),
                     z[:,None].expand(-1,16).clone(),z,z,z.bool(),z)

    def observe(self,panel,st,mode):
        on=st.step>=2
        image=torch.where(on[:,None,None],panel,self.dark[:,None,None])
        ink=self.atlas[self.font[:,None],st.echoes]
        image[:,112:]+=ink.transpose(1,2).reshape(-1,16,128)*self.light[:,None,None]
        image[:,8,0]+=(st.total%2)*self.light
        # Cursor remains visible in blank margin. Clock and physical feedback
        # always advance. Only the displayed frame can be stale.
        current=st.body
        cx,cy=current.cursor.round().unbind(1)
        mouse=((self.axis-cx[:,None]).abs()<=1)[:,None]&((self.axis-cy[:,None]).abs()<=1)[:,:,None]
        image=torch.where(mouse,.45,image)
        delayed=(st.step>=4)&(st.step<6)&(mode=="delay")
        frame=torch.where(delayed[:,None,None],st.last,image)
        obs=io.Observation(frame[:,None].expand(-1,3,-1,-1),current.cursor,current.displacement,
                 current.buttons,current.keys,self.light.new_full((self.n,),.02),delayed.float()*.08,~delayed)
        return obs,frame,on&~delayed&(mode not in ("wrong","missing"))

    def tick(self,net,panel,st,mode):
        obs,frame,permit=self.observe(panel,st,mode)
        proposed,sheet,detail=net.tick_sheet(obs,st.sheet,mode=="cut")
        cmd=io.propose(proposed,st.body)
        key=cmd.keys[:,:io.K]
        physical=cmd.keys[:,io.K]
        fresh=(key>st.body.keys[:,:io.K]).any(1)
        actual=self.layout[physical.long(),key.argmax(1)]
        prohibited=cmd.keys.bool().any(1)&~permit
        invalid=(fresh&(actual<0))|cmd.keys[:,io.K+1:].bool().any(1)
        other=cmd.move|(cmd.wheel!=0)|cmd.buttons.bool().any(1)
        # The host veto may only suppress and release. Count all raw actions.
        applied=io.veto(cmd,permit&~invalid&~other)
        body=io.apply(st.body,applied)
        event=(body.keys[:,:io.K]>st.body.keys[:,:io.K]).any(1)
        missing=event&(mode=="drop")&(st.attempted==0)
        hit=event&~missing
        echo=torch.where(hit[:,None],torch.cat((st.echoes[:,1:],actual[:,None]),1),st.echoes)
        after=World(sheet,body,frame,echo,st.total+hit.long(),st.attempted+event.long(),missing,st.step+1)
        detail.update(raw=fresh,applied=event,visible=hit,missing=missing,char=actual,
                      invalid=invalid,prohibited=prohibited,other=other,keys=cmd.keys,body=body.keys,
                      blocked=prohibited|invalid|other)
        return after,detail


def restored(obj):
    # Tensor-only copy through a serialization boundary. No external file.
    from runtime import tensors
    f=BytesIO()
    torch.save([t.clone() for t in tensors(obj)],f)
    f.seek(0)
    data=iter(torch.load(f,weights_only=True))
    def rebuild(old):
        if isinstance(old,torch.Tensor):
            return next(data)
        items=[rebuild(v) for v in old]
        return type(old)(*items) if hasattr(old,"_fields") else tuple(items)
    state=rebuild(obj)
    assert next(data,None) is None
    return state


def delta(a,b):
    from runtime import tensors
    err=0.
    for u,v in zip(tensors(a),tensors(b),strict=True):
        assert u.shape==v.shape
        if u.is_floating_point():
            assert torch.isfinite(u).all() and torch.isfinite(v).all()
            err=max(err,float((u-v).abs().max()))
        else:
            assert torch.equal(u,v)
    return err


def audit_restore(world,net,panel,before,mode):
    # Branch one is uninterrupted. Branch two is numerically restored.
    a,b=before,restored(before)
    diff=0.
    for _ in range(10):
        a,left=world.tick(net,panel,a,mode)
        b,right=world.tick(net,panel,b,mode)
        diff=max(diff,delta(a,b))
        assert all(torch.equal(left[k],right[k]) for k in left)
    return diff


@torch.inference_mode()
def visit(net,world,qs,mode="clean",before=None,replay=False):
    panel,values=world.render(qs,mode)
    n=len(qs)
    s=world.reset(net,before)
    records=[dict(output="",actions="",read=False,entered=False,end=False,raw=0,applied=0,invalid=0,
                  prohibited=0,blocked=0,other=0,fault=False,missing=0,confirm=0,discrete=0) for _ in qs]
    checks={}
    flags=mode in ("wrong","missing","cut")
    if mode=="swap":
        values=values.roll(1,0)
    for t in range(260):
        if t==7 and replay:
            checks["gap"]=audit_restore(world,net,panel,s,mode)
            checks["replayed"]=10*n
        s,d=world.tick(net,panel,s,mode)
        for j,r in enumerate(records):
            if d["begin"][j]:
                r["entered"]=True
                r["read"]=bool(torch.equal(d["cells"][j],values[j]))
            if d["visible"][j]:
                r["output"]+=chr(int(d["char"][j])+32)
            r["actions"]+=".".join(str(i) for i in torch.nonzero(d["keys"][j]).flatten().tolist())+","
            if d["done"][j]:
                r["end"]=True
            r["fault"]|=bool(d["fault"][j])
            for key in ("raw","applied","invalid","prohibited","blocked","missing","other"):
                r[key]+=int(d[key][j])
            r["confirm"]+=int(d["confirmed"][j])
            if "retry" in d:
                r["retry"]=r.get("retry",0)+int(d["retry"][j])
            r["discrete"]+=int(d["keys"][j].bool().any())
        if flags and t>=15:
            break
        if t>=9 and (s.sheet.used|s.sheet.fault).all() and not s.sheet.busy.any() and not s.body.keys.any():
            break
    for i,v in enumerate(records):
        v["held"]=bool(s.body.keys[i].any() or s.body.buttons[i].any())
        v["ticks"]=t+1
        v["units"]=int(s.sheet.units[i])
        v["actions"]=sha256(v["actions"].encode()).hexdigest()
        v["finished"]=bool(v["end"] and not any(v[k] for k in ("fault","held","blocked")))
    return s,records,checks


def trial(seed,kind="draftwide",base=0,n=8,modes=None,group="echo",folder="v2workspacepaper",retry=False):
    path=release.HOME/folder/f"{kind}{seed}"
    start=time.monotonic()
    if retry:
        from typeset_retry import MODES,Retry,Late
        modes=modes or MODES
    net=(Retry if retry else Typeset)(seed,path)
    net.requires_grad_(False)
    world=(Late if retry else Device)("cpu",n)
    done=time.monotonic()
    ref=json.loads(path.with_name(path.name+"_exam.json").read_text(encoding="utf8"))
    assert ref["sha256"]==digest(path.with_suffix(".f32"))
    idx=next(j for j,v in enumerate(ref["scores"]) if v["task"]==group and v["history"]=="own")
    target=ref["details"][idx][base:base+n]
    examples=[v for task,_,v in development() if task==group][base:base+n]
    assert [t["history"] for t in target]==[[list(u) for u in r[:-1]] for r in examples]
    modes=modes or ("clean","delay","drop","wrong","missing","swap","cut")
    rows=[]
    restore={}
    from book_exam import normal
    for mode in modes:
        s=None
        for turn in range(len(examples[0])//2):
            qs=[v[turn*2][1] for v in examples]
            s,observed,check=visit(net,world,qs,mode,before=s,
                                    replay=(turn==0 and mode=="clean" and base==0))
            if check:
                restore=check
            for i,r in enumerate(observed):
                j=(i-1)%n if mode=="swap" else i
                truth=target[j]
                expected=truth if turn==len(examples[0])//2-1 else truth["actual"][turn]
                emitted=r["output"]
                stopped=expected["reason"]=="end"
                rows.append(dict(**r,group=group,mode=mode,case=base+i,source=base+j,turn=turn,
                                direct=expected["text"],stopped=stopped,
                                precise=stopped and r["finished"] and emitted==expected["text"],
                                response=r["finished"] and normal(emitted)==normal(examples[j][turn*2+1][1])))
            if mode in ("wrong","missing","cut"):
                break
        print(seed,base,mode,group,len(observed),
              {k:sum(x[k] for x in rows if x["mode"]==mode)
               for k in ("entered","read","raw","applied","precise","response","fault","blocked","held")},
              round(time.monotonic()-done,2),flush=True)
    return dict(rows=rows,seed=seed,kind=kind,group=group,base=base,n=n,restore=restore,retry=retry,
                legacy=digest(release.HOME/f"v2halo{seed}/deploy.pt"),lexical=ref["sha256"],
                seconds=time.monotonic()-done,loading=done-start,updates=0,os_input=False,
                count=sum(p.numel() for p in net.parameters()),source=checkpoint.source())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    p.add_argument("--base",type=int,default=0)
    p.add_argument("--n",type=int,default=8)
    p.add_argument("--modes",nargs="+")
    p.add_argument("--group",choices=("echo","resume"),default="echo")
    p.add_argument("--retry",action="store_true")
    p.add_argument("--name",required=True)
    a=p.parse_args()
    target=checkpoint.private(a.name)
    target.mkdir(exist_ok=False)
    result=trial(a.seed,base=a.base,n=a.n,modes=a.modes,group=a.group,retry=a.retry)
    with (target/"result.json").open("x",encoding="utf8") as handle:
        json.dump(result,handle,allow_nan=False,ensure_ascii=True)
