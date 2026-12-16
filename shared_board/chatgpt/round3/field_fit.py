"""R3FIELD. Paired local courses and autonomous simulations."""
import argparse
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from field_cell import Field,CODE,TAGS,SIZE,SIDE,STEPS,LIMIT,DONE,number
from ink_world import practice,checksum,PATH
from field_world import make,SALTS,PANELS,codes
from gesture_train import HOME,OUT,save,checksum as modelsum

BATCH=128
UPDATES=2400


def local(seed,total=4096):
    w=practice(seed,total)
    grid=torch.arange(PATH)[None]
    i,t=torch.where(grid<w.lengths[:,None])
    n=len(t)
    pos=w.paths[i,t]
    edge=w.lengths[i]-1
    prev=pos-w.paths[i,(t-1).clamp_min(0)]
    next_=w.paths[i,(t+1).minimum(edge)]-pos
    offsets=torch.tensor(STEPS+((0,0),))
    cursor=pos[:,None]+offsets
    address=cursor[...,1]*SIDE+cursor[...,0]
    near=torch.tensor([(x,y) for y in (-1,0,1) for x in (-1,0,1)])
    hood=cursor[:,:,None]+near
    assert hood.min()>=0 and hood.max()<SIDE
    index=hood[...,1]*SIDE+hood[...,0]
    light=w.photo[:,0].reshape(total,SIZE)[i[:,None,None],index]
    when=w.mark[i[:,None],address]
    assert (when[:,-1]==t).all()
    goal=when.lt(PATH).float()
    tip=(when.eq(0)|when.eq(edge[:,None])).float()
    seen=when.le(t[:,None]).float()
    quiet=goal*(1-seen)
    move=(next_[:,None]==offsets).all(-1)
    assert move.sum(-1).eq(1).all()
    action=move.long().argmax(-1)
    truth=(light,seen,prev,goal,tip,quiet,action)
    assert all(len(k)==n for k in truth)
    return truth


def objective(net,item):
    photo,visited,previous,goal,start,residual,command=item
    m,active,pred=net(photo,visited,previous)
    bce=F.binary_cross_entropy_with_logits
    detect=bce(m[...,0],goal)
    locate=bce(m[...,1],start,weight=goal*(1.+5.*start))
    uncovered=bce(active,residual)
    choose=F.cross_entropy(pred,command)
    return detect+locate+uncovered+choose,(pred.detach().argmax(1)==command).float().mean()


def smoke(dev):
    sample=local(3,64)
    count=[]
    for arm in "CG":
        policy=Field(arm).to(dev)
        count.append(number(policy))
        ce,acc=objective(policy,tuple(v[:BATCH].to(dev) for v in sample))
        ce.backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in policy.parameters())
        small=practice(3,8)
        with torch.no_grad():
            st=policy.activate(small.photo[:,0].to(dev),small.start.to(dev))
            for mode in ("normal","erase","pool"):
                cmd,state=policy.step(st,mode)
                assert cmd.max()<=DONE and state.pressure.eq(cmd.eq(8)).all()
    print("paired field parameters",count,flush=True)
    assert max(count)<=1.01*min(count)


def fit(tag,dev,code=CODE,build=Field,steps=UPDATES,lessons=local,cost=objective):
    seed=int(tag[-1])
    before=int(time.time())
    torch.manual_seed(572341+seed)
    net=build(tag[0]).to(dev)
    start=modelsum(net)
    data=lessons(seed)
    g=torch.Generator().manual_seed(214043+seed)
    order=torch.randint(len(data[0]),(steps,BATCH),generator=g)
    signature=checksum(*data,order)
    items=[v.to(dev) for v in data]
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001,fused=dev=="cuda")
    log=[]
    curve=[]
    for step,j in enumerate(order.to(dev).unbind(0),1):
        sample=tuple(v.index_select(0,j) for v in items)
        opt.zero_grad(set_to_none=True)
        loss,acc=cost(net,sample)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        log.append(torch.stack((loss.detach(),acc,norm)))
        if step==1 or step%100==0:
            batch=torch.stack(log)
            assert torch.isfinite(batch).all()
            ce,hit,magnitude=batch.mean(0).tolist()
            curve.append(dict(i=step,updates=len(log),loss=ce,rate=hit,grad=magnitude))
            log=[]
            if step%800==0:
                print(tag,step,round(hit,6),int(time.time())-before,flush=True)
    final=modelsum(net)
    assert final!=start and sum(z["updates"] for z in curve)==steps
    path=HOME/code
    path.mkdir(exist_ok=True,parents=True)
    torch.save(net.cpu().state_dict(),path/(tag+".pt"))
    save(OUT/code/(tag+"_fit.json"),dict(tag=tag,seed=seed,updates=steps,batch=BATCH,parameters=number(net),
         practice=signature,examples=len(items[0]),model=final,initial=start,started=before,ended=int(time.time()),
         threshold=float(net.release.detach().sigmoid()),shunt=float(net.inhibition.detach().sigmoid()),
         lift=float(net.lift.detach()),curve=curve))
    return net.to(dev).eval().requires_grad_(False)


@torch.inference_mode()
def film(net,scene,dev,mode,limit=LIMIT):
    state=net.activate(scene.sensor.to(dev),scene.pen.to(dev))
    if mode=="exchange":
        n=len(scene.pen)//2
        assert torch.equal(scene.pen,scene.pen.roll(n,0))
        state=state._replace(presence=state.presence.roll(n,0),start=state.start.roll(n,0))
    out=[]
    for t in range(limit):
        action,state=net.step(state,mode)
        out.append(action)
        if t%32==31 and not state.running.any():
            break
    movie=torch.stack(out,1)
    return codes(F.pad(movie,(0,limit-len(out)),value=DONE).cpu())


def evaluate(net,tag,dev,code=CODE,salts=SALTS,panels=PANELS,source=make):
    start=int(time.time())
    cases={}
    for salt in salts:
        for kind in panels:
            world=source(salt,kind)
            modes=("normal","exchange","erase","pool") if kind=="mixed" else ("normal",)
            for mode in modes:
                shots=film(net,world,dev,mode)
                label=kind if mode=="normal" else mode
                cases[f"{salt}_{label}"]=dict(proof=world.evidence(),actions=shots)
        print(tag,salt,len(cases),flush=True)
    save(OUT/code/(tag+"_test.json"),dict(tag=tag,started=start,ended=int(time.time()),
                                          checksum=modelsum(net),panels=cases))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--device",default="cuda")
    a.add_argument("--jobs",nargs="*",choices=TAGS,default=[])
    q=a.parse_args()
    torch.set_num_threads(1)
    smoke(q.device)
    for name in q.jobs:
        model=fit(name,q.device)
        evaluate(model,name,q.device)
