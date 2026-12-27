"""INKPAIR. Same request, two self-chosen drafts, two subsequent replies.
python -I -B inkpair.py INPUTS TRIALS 1
python -I -B inkpair.py INPUTS TRIALS 2 port
Reuse the FIELDKIT writer and score original greedy replay separately.
"""
from pathlib import Path
import sys,time,os,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fieldkit_read as base
from fieldkit_read import c,p,cache,split,FIXED,INPUTS,order

MODES=("intact","sham","all","pen","complement","zero","layers","rivet","rolling","request")
DRAW=("original","sampled")


def rolls(i,key):
    import torch
    g=torch.Generator(device="cpu").manual_seed(31971001+257*i+int(key,2))
    return torch.rand((6,12),generator=g,dtype=torch.float64)


def draft(clock,mask,lines,state,uniform):
    # Same voltage-to-piece rule as seafold_read.answer for direct questions,
    # same longer cap for every story and every control.
    from seafold_read import freeze,torch
    prob,state=clock.advance(lines,state)
    start=freeze(state)
    ids,bads=[],[]
    alive=torch.ones(12,dtype=torch.bool)
    for tick in range(768):
        if not alive.any():break
        scores=prob.masked_fill(~mask,-torch.inf)
        if tick<6 and uniform is not None:
            cdf=scores.double().softmax(-1).cumsum(-1)
            cdf[:,-1]=1.
            chosen=(cdf<=uniform[tick,:,None]).long().sum(-1)
        else:
            chosen=scores.argmax(-1)
        assert torch.isfinite(prob).all()and mask[chosen].all()
        ids.append(torch.where(alive,chosen,-1))
        bads.append(alive&~mask[prob.argmax(-1)])
        clock.x[:,0].copy_(chosen)
        nxt=clock.one()
        state=torch.where(alive[:,None].to(nxt.device),nxt[:,4096:],state)
        clock.buf.copy_(state)
        prob=nxt[:,:4096].cpu().clone()
        clock.ticks+=1
        alive=alive&chosen.ne(3)
    return dict(start=start,end=freeze(state),ids=torch.stack(ids,1).tolist(),
                bad=torch.stack(bads,1).sum(1).tolist()),state


def change(pair,idx,mode,cuts):
    assert mode in MODES and idx in (0,1)
    this=pair[idx]
    that=pair[1-idx]
    pen=slice(cuts["own"].start,cuts["own"].start+128)
    assert pen.stop<=cuts["own"].stop
    if mode=="intact":return this
    if mode=="all":return that.clone()
    ans=this.clone()
    if mode=="complement":
        ans.copy_(that)
        ans[:,pen]=this[:,pen]
    elif mode=="pen":ans[:,pen]=that[:,pen]
    elif mode=="zero":ans[:,pen]=0
    elif mode=="sham":ans[:,pen]=this[:,pen]
    else:ans[:,cuts[mode]]=that[:,cuts[mode]]
    return ans


def examine_group(clock,mask,view,i,key,again,guard):
    from seafold_read import answer,freeze
    cuts=p.spans(clock.layout)
    _,initial=clock.advance(view["context"])
    digest=freeze(initial)
    end={}
    result={}
    for name in order(DRAW,again):
        tape,after=draft(clock,mask,view["branches"]["story"],initial.clone(),
                        rolls(i,key) if name=="sampled" else None)
        math,end[name]=answer(clock,mask,view["after"][0],after)
        result[name]=dict(story=tape,arithmetic=math,replies={})
        assert freeze(initial)==digest and math["end"]==freeze(end[name])
    assert result["original"]["story"]["start"]==result["sampled"]["story"]["start"]
    snapshots=[end[n]for n in DRAW]
    guard()
    for m in order(MODES,again):
        for name in order(DRAW,again):
            state=change(snapshots,DRAW.index(name),m,cuts)
            witness,after=answer(clock,mask,view["after"][1],state)
            person,after=answer(clock,mask,view["after"][2],after)
            result[name]["replies"][m]=[witness,person]
        for n in DRAW:assert result[n]["arithmetic"]["end"]==freeze(end[n])
    for name in DRAW:
        a=result[name]["replies"]
        b=result[DRAW[1-DRAW.index(name)]]["replies"]
        assert a["intact"]==a["sham"]==b["all"]
    return result


def examination(clock,views,mask,again,guard,i):
    runs={}
    for key in order(views,again):
        guard()
        runs[key]=examine_group(clock,mask,views[key],i,key,again,guard)
    return runs


def check_prior(group,original):
    a=group["original"]
    assert a["story"]==original["replies"]["story"]
    assert [a["arithmetic"],*a["replies"]["intact"]]==original["after"]


def scripts():
    return dict(base.scripts(),inkpair=cache.sha(Path(__file__).read_bytes()))


def fixtures():
    import torch
    cuts={"own":slice(23,159),"layers":slice(0,10),"rivet":slice(10,15),
          "rolling":slice(15,20),"request":slice(20,23)}
    x,y=torch.ones((12,159)),torch.full((12,159),2.)
    pair=(x,y)
    for idx in (0,1):
        result={m:change(pair,idx,m,cuts)for m in MODES}
        assert torch.equal(result["intact"],result["sham"])
        assert torch.equal(result["pen"],change(pair,1-idx,"complement",cuts))
        assert torch.equal(result["all"],pair[1-idx])
        for m,n in (("zero",128),("pen",128),("complement",31),("rivet",5),
                    ("rolling",5),("request",3),("layers",10)):
            assert (result[m]!=pair[idx]).sum()==12*n
    assert x.eq(1).all() and y.eq(2).all()
    draws=[rolls(i,k)for i in (1,2,3)for k in c.GROUPS]
    assert len({v.numpy().tobytes() for v in draws})==24
    assert torch.equal(draws[0],rolls(1,"000"))
    assert all(v.shape==(6,12)and v.min()>=0 and v.max()<1 for v in draws)
    print("INKPAIR disjoint transfers and reproducible draws verified")


def consume(src,out,i,port,stage):
    import briar_read as r
    from briar_read import torch,w
    started=time.monotonic()
    assert stage in ("exam","repeat")
    f,mark=p.source_path(out,i,port)
    data=sys.stdin.buffer.read(cache.SIZE+1)
    cache.verify(data,mark)
    home=split(src,cache.mirror(out,f,data))
    dest=home/f"v2inkpair{i}"
    dest.mkdir(exist_ok=True)
    report=dest/(stage+".json")
    old=home/f"v2fieldkit{i}"
    a,b=(w.read(old/(part+".json"))["proof"] for part in ("exam","repeat"))
    assert a==b and a["scripts"]==base.scripts()and mark==a["ref"]["whole"]
    earlier=w.stamp(a)
    again=stage=="repeat"
    if report.exists():
        check=w.read(report)["proof"]
        assert check["ref"]==a["ref"]and check["scripts"]==scripts()and check["field"]==earlier
        assert not again or check==w.read(dest/"exam.json")["proof"]
        return
    cache.local_wire(w,f,data)
    if port:from storyport_read import source
    else:source=r.source
    heat=[]
    def guard():
        heat.append(r.guard(home))
        assert time.monotonic()-started<3600 and torch.cuda.max_memory_allocated()<=r.k.LIMIT
    with torch.no_grad():
        guard()
        net,ref=source(home,i,"whole")
        assert ref==a["ref"] and mark==w.flat(net)
        clock=r.Clock(net,"cuda")
        ids=r.blue.b.encoder(home)
        mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        assert w.stamp(mask.tolist())==a["mask"]and clock.proof==a["clock"]
        q=c.cases()
        assert c.check(q)==FIXED
        packets=c.stimuli(q,ids)
        assert c.stamp(packets)==INPUTS
        reference=w.read(old/"tapes.json")["taught"]
        assert w.digest(old/"tapes.json")==a["tapes"]
        runs=examination(clock,packets["taught"],mask,again,guard,i)
        for key,group in runs.items():
            check_prior(group,reference[key])
        guard()
        assert w.flat(net)==mark
        path=dest/"tapes.json"
        if not again and not path.exists():r.note(path,runs)
        assert w.read(path)==runs
        proof=dict(ref=ref,field=earlier,tapes=w.digest(path),signals=INPUTS,cases=FIXED,scripts=scripts(),
                   mask=a["mask"],steps=clock.ticks,clock=clock.proof,layout=[list(s)for s in clock.layout])
        if again:assert proof==w.read(dest/"exam.json")["proof"]
        r.note(report,dict(proof=proof,seconds=time.monotonic()-started,peak=torch.cuda.max_memory_allocated(),
                           temperature=max(heat)))
        print("INKPAIR",i,stage,w.stamp(proof),clock.ticks,flush=True)


if __name__=="__main__":
    from study_yielding import Cooperative
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["check"]:fixtures();sys.exit(0)
    assert len(sys.argv)in (4,5,6)
    src,out=map(Path,sys.argv[1:3])
    i=int(sys.argv[3])
    assert src==src.resolve() and out==out.resolve() and i in (1,2,3)
    assert len(sys.argv)==4 or sys.argv[4]in ("local","port")
    port=len(sys.argv)>4 and sys.argv[4]=="port"
    assert port==(i!=1)
    if len(sys.argv)==6:consume(src,out,i,port,sys.argv[5])
    else:
        f,mark=p.source_path(out,i,port)
        if port and os.getenv("MIDLINE_COPY"):
            import study_twin as twin
            fast=Path(os.environ["MIDLINE_COPY"])
            twin.valid(out,fast)
            data=twin.twin(out,fast,f)
        else:
            with Cooperative(f)as inp:data=inp.read()
        cache.verify(data,mark)
        for stage in ("exam","repeat"):
            cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),str(i),
                 "port"if port else "local",stage]
            subprocess.run(cmd,input=data,check=True,timeout=3810)
