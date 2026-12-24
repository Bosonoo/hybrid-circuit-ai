"""ESTUARY, frozen visual choices on an event clock, no OS inputs."""
from pathlib import Path
from time import monotonic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import estuary_cell as e
import signpostr_run as r
from signpost_world import material,layout,COUNT,FEEDBACK,stamp
from signpostr_world import held_material
from signpost_cell import State
from signpost_grade import board

DRAW=9301223
N=COUNT*2
DEPTH=(0,4,8,16,32)
KEY=("base","parallel","oneway","modes","chain")
SOURCE=("estuary_cell","estuary_run","signpost_world","signpostr_world",
        "signpostr_run","signpost_run","signpost_cell","signpost_grade","signpostr_train")


def site(h,i,kind):
    return h/f"v2estuary{kind}{i}"


def method():
    return {s:r.digest(Path(__file__).with_name(s+".py"))for s in SOURCE}


def cards():
    rng=np.random.default_rng(DRAW)
    used={t.tobytes()for parts in (material(),held_material())for a in parts for t in a.reshape(-1,25)}
    pool=[]
    while len(pool)<COUNT*37*2:
        for u in rng.integers(2,size=(16000,25),dtype=np.uint8):
            if 9<=u.sum()<=16 and u.tobytes()not in used:
                used.add(u.tobytes())
                pool.append(u)
                if len(pool)==COUNT*37*2:break
    pics=np.stack(pool).reshape(37,COUNT,2,25)
    index=np.arange(N)
    dup=lambda a:a.repeat(2,axis=0)
    x=dup(rng.integers([1,1],[63,35],size=(COUNT,2)))
    pairs=[(dup(a),dup(layout(rng,COUNT)),dup(rng.integers(0,2,COUNT)))for a in pics]
    pairs[0][2][:]^=index%2
    icons,first,y=pairs[0]
    # Teaching repeats and corrections use other positions, same nominal pair.
    again=[(icons,dup(layout(rng,COUNT)),y)for _ in range(3)]
    end=dup(layout(rng,COUNT))
    while True:
        same=(end==first).all(2).any(1)
        if not same.any():break
        end[same]=dup(layout(rng,int(same.sum())//2))
    order=dup(rng.integers(0,2,COUNT))
    return (x,pairs,again,end,order,
            stamp(x,*(s for b in pairs+again for s in b),end,order))


def digest(bank):return stamp(*(bank[k]for k in sorted(bank)))


def snapshot(start):
    x,d,s,valid=start
    return stamp(x,d,*[t.numpy() for t in s],valid)


def pause(start,savepath,exam):
    # Reload the actual private numerical tensors. In a new process the
    # independent prefix must reproduce the checkpoint before it can resume.
    x,d,state,ok=start
    content=dict(x=x,down=d,memory=state.memory.numpy(),eligibility=state.eligibility.numpy(),
                 held=state.held.numpy(),valid=ok)
    if exam:
        r.save(savepath,content)
    with np.load(savepath,allow_pickle=False) as a:
        assert set(a.files)==set(content)
        for name,z in content.items():assert np.array_equal(a[name],z)
        restored=State(*(torch.from_numpy(a[s].copy())for s in State._fields))
        other=(a["x"].copy(),a["down"].copy(),restored,a["valid"].copy())
    assert snapshot(other)==snapshot(start)
    return other,dict(file=r.digest(savepath),state=snapshot(start))


def learn(net,hand,start,pair):
    x,d,s,ok=start
    art,pos,y=pair
    log={}
    new,info=r.run_board(net,hand,(x.copy(),d.copy(),r.duplicate(s)),art,pos,"show",log)
    end,h=board(info,log,x,art,pos,y,"show")
    assert np.array_equal(end,new[0])
    act=log["show_actual"]
    visible=FEEDBACK[(act==y).astype(int)].copy()
    visible[act<0]=0
    blank=r.wait_for_mark(net,hand,new,r.QUIET)
    assert r.proof(blank[-1])==r.proof(new[-1])
    body,proof=r.signal(net,hand,blank,visible)
    nxt=(*body,ok&h["valid"])
    return nxt,dict(before=snapshot(start),after=snapshot(nxt),stimulus=stamp(*pair),
         raw=digest(log),offered=int(h["preferred"].sum()),good=int(h["correct"].sum()),
         valid=int(h["valid"].sum()),held=int(h["held"].sum()),guard=int(h["prior"].sum()),
         leaks=int(h["quiet"].sum()),outcome=proof["display"],released=int(h["release"].sum()),
         clipping=net.clipped,operations=net.components)


def ask(net,hand,start,art,y,positions,order):
    x,d,s,ok=start
    old=snapshot(start)
    v=[]
    proofs=[]
    margin=[]
    for t in (0,1):
        z=order^t
        displayed=r.arrange(art,z)
        tape={}
        _,info=r.run_board(net,hand,(x.copy(),d.copy(),r.duplicate(s)),displayed,positions,"seek",tape)
        _,res=board(info,tape,x,displayed,positions,y^z,"seek")
        v.append(res)
        proofs.append(digest(tape))
        q=tape["seek_q"]
        a=np.arange(N)
        margin.append(q[a,y^z]-q[a,(1-y)^z])
    assert snapshot(start)==old and np.array_equal(*margin)
    series=dict(start=old,tapes=proofs,previous=ok.tolist(),margin=margin[0].tolist(),
         truth=y.tolist(),layout=order.tolist())
    for s in ("choose","hit","valid","prior","held","release","quiet"):
        series[s]=[u[s].tolist()for u in v]
    return series


def panel(net,hand,q,exam):
    x,pairs,repeats,end,order,seal=cards()
    s=(x,np.zeros(N,bool),net.initial(N),np.ones(N,bool))
    events={}
    probes={}
    resumes={}
    def show(label,start,scene):
        n,events[label]=learn(net,hand,start,scene)
        return n
    def branch(label,start):
        new,resumes[label]=pause(start,q/(label+".npz"),exam)
        return new
    def review(name,state,y):
        probes[name]=ask(net,hand,state,pairs[0][0],y,end,order)
    def patch(state,which):
        x,d,old,ok=state
        alt=e.altered(old.memory,which,net.method)
        return x,d,old._replace(memory=alt),ok
    def course(name,head,y,checks=False):
        start=branch(name+"_begin",head)
        review(name+"_0",start,y)
        for k,card in enumerate(pairs[5:],1):
            start=show(name+"_"+str(k),start,card)
            if k in DEPTH:
                if k==8:start=branch(name+"_middle",start)
                review(name+"_"+str(k),start,y)
                if checks and k==8 and net.method=="chain":
                    identity=patch(start,"sham")
                    assert snapshot(identity)==snapshot(start)
                    review(name+"_sham",identity,y)
                    assert probes[name+"_sham"]==probes[name+"_8"]
                    review(name+"_all",patch(start,"full_swap"),y)
    y=pairs[0][2]
    first=show("first",s,pairs[0])
    course("once",first,y)
    now=first
    for k in range(1,5):
        now=show("prefix"+str(k),now,pairs[k])
        if k in (2,4):now=show("repeat"+str(k),now,repeats[k//2-1])
    # Sibling histories branch from the same pre-correction state.
    saved=branch("prior",now)
    rev=show("revision",saved,(*repeats[2][:2],1-y))
    assert snapshot(saved)==snapshot(now)
    course("retain",saved,y,True)
    course("revise",rev,1-y,True)
    if net.method=="chain":
        for code,action in (("zero","slow_zero"),("swap","slow_swap")):
            for title,head,label in (("retain",saved,y),("revise",rev,1-y)):
                other=patch(head,action)
                # Before any further mark, hidden slow levels cannot affect the decision.
                assert torch.equal(net.seen(head[2].memory),net.seen(other[2].memory))
                begin=title+code
                for k,card in enumerate(pairs[5:13],1):other=show(begin+str(k),other,card)
                review(begin,other,label)
    return dict(deck=seal,events=events,probes=probes,files=resumes,
                clipped=net.clipped,operations=net.components)


def old_deck(net,hand,p):
    out={}
    for scenario in ("single","crowd"):
        waves,record=r.trial(net,hand,scenario,"new")
        stats,_,_=r.score(scenario,record,waves,"new")
        src=p/("contrast_new_"+scenario+".json")
        reference=r.read(src)
        assert r.digest(src)==r.read(p/"exam.json")["trials"]["contrast_new_"+scenario]
        if net.method=="base":assert digest(waves)==reference["evidence"]
        out[scenario]=dict(source=r.digest(src),before=reference["evidence"],actual=digest(waves),
                           correct=stats["complete"],eligible=stats["valid_pairs"])
    net.clipped=net.components=0
    return out


@torch.inference_mode()
def run(h,i,kind,phase):
    assert kind in ("signed","gru")and i in (1,2,3)and phase in ("exam","replay")
    assert set(KEY)==set(e.METHODS)
    path=site(h,i,kind)
    path.mkdir(exist_ok=True)
    old=r.directory(h,kind,i)
    trained,hand,cfg=r.restore(h,kind,i)
    assert r.raw_weights(hand)==cfg["hand"]
    manifest=dict(method=method(),settings=r.digest(old/"settings.json"),
                  fit=r.digest(old/"result.json"),owner=r.raw_weights(trained),arm=kind,
                  seed=i,engine=str(torch.__version__),count=cfg["count"],
                  impulse=e.impulse(),grid=list(DEPTH),seed_images=DRAW)
    for name in KEY if phase=="exam"else KEY[::-1]:
        t=monotonic()
        root=path/name
        root.mkdir(exist_ok=True)
        dst=root/(phase+".json")
        if dst.exists():
            assert r.read(dst)["proof"]["config"]==manifest
            continue
        model=e.Levels(trained,name)
        assert r.raw_weights(model)==manifest["owner"]
        control=old_deck(model,hand,old)
        study=panel(model,hand,root,phase=="exam")
        assert r.raw_weights(model)==manifest["owner"]and r.raw_weights(hand)==cfg["hand"]
        proof=dict(config=manifest,method=name,baseline=control,study=study,
                   memory=model.levels*32,extra=(model.levels-1)*32)
        if phase=="replay":assert proof==r.read(root/"exam.json")["proof"]
        r.store(dst,dict(proof=proof,seconds=monotonic()-t))
        print("ESTUARY",i,kind,name,phase,control["crowd"]["correct"],round(monotonic()-t,1),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3],sys.argv[4])
