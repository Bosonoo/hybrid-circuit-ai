"""UNDERLINE. Same reader and spelling evidence, auxiliary attention loss removed after fitting."""
from pathlib import Path
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import underline_cases as c
import deskbrief as db
from deskbrief import r,cell,signature,digest,put,read,revised,fore

LOCK="78f9a88c42b51f7dce64f6608b562072e17e9b2a4830d518050060f584ec0c0f"
CODE=("underline_run","underline_cases",*db.FILES)
ARMS=(*c.ARMS,"frozen")
VISITS=("joint","no_page","no_request","request","twin","reverse","zero")


def folder(h,a,i,k):
    return h/("v2underline"+k+a+str(i))


def course():
    return c.build("learn")


def tag_positions(rows):
    correct=torch.tensor([c.labels(row) for row in rows])
    gen=torch.Generator().manual_seed(c.SALT+9921)
    order=torch.rand(correct.shape,generator=gen).argsort(1)
    random=correct.gather(1,order)
    assert torch.equal(random.sort(1).values,correct.sort(1).values)
    return correct,random


def config(earlier,parent):
    assert c.lock()==LOCK
    labels,shuffled=tag_positions(course())
    return dict(**earlier,base=signature(earlier),forms=LOCK,parent=parent,
           coeff=.1,unchanged=int(labels.eq(shuffled).sum()),targets=labels.numel(),
           permutation=signature(shuffled.tolist()),additional={f:digest(Path(__file__).with_name(f+".py")) for f in CODE})


def correct(pair,labels,locations):
    buf=torch.cat([x.pieces[:,:cell.SPAN] for x in pair],1)
    check=buf.gather(1,locations[:,:,None].expand(-1,-1,cell.DIGITS))
    return torch.equal(check,labels)


def loss(net,readout,labels,attention,scale):
    spelling=cell.cost(net,readout,labels)
    values=readout.evidence.gather(1,attention.reshape(-1,1))
    note=-torch.log(values.clamp_min(1.e-12)).mean()
    return spelling+scale*note,spelling,note


def train(p,cfg,arm,bundle,destinations):
    net=r.fresh(cfg["kind"],cfg["seed"])
    assert cfg["initial"]==r.checksum(net)
    order=r.schedule(cfg["seed"])
    optimizer=torch.optim.Adam(net.parameters(),lr=cfg["rate"])
    samples=[]
    t=time.monotonic()
    places=destinations[int(arm=="shuffled")]
    scale=0. if arm=="spell" else cfg["coeff"]
    for step,ids in enumerate(order,1):
        pair,q,labels,sham=r.take(bundle,ids)
        optimizer.zero_grad(set_to_none=True)
        bank=net.load_pair(pair,cell.phase("signed",sham))
        # The additional targets are consumed after reading. No deployment hook.
        readout=net.hear(bank,q)
        total,spell,aim=loss(net,readout,labels,places[ids],scale)
        total.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"],error_if_nonfinite=True)
        optimizer.step()
        if step in (1,2) or step%64==0:
            samples.append(dict(step=step,loss=round(total.item(),8),spelling=round(spell.item(),8),
                              focus=round(aim.item(),8),norm=round(grad.item(),8)))
    file=p/(arm+".pt")
    if not file.exists():
        r.atomic(file,lambda f:torch.save(net.state_dict(),f))
    checksum=r.checksum(net)
    record=dict(settings=signature(cfg),mode=arm,file=digest(file),flat=checksum,
                 samples=samples,seconds=round(time.monotonic()-t,4))
    assert record["flat"]!=cfg["initial"]
    copy=r.fresh(cfg["kind"],cfg["seed"])
    copy.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
    assert r.checksum(copy)==checksum
    put(p/(arm+".json"),record)
    print("trained",arm,record["seconds"],samples[-1]["spelling"],flush=True)


def totals(row):
    hit=np.asarray(row["exact"])
    assert hit.shape==(128,6)
    return dict(both=int(hit.reshape(64,12).all(1).sum()),one=int(hit.all(1).sum()),words=int(hit.sum()),
        opposite=int(np.sum(row["opposite"])),side=int(np.sum(row["side"])),ties=int(np.sum(row["tie"])),
        **{k:int(hit[:,j].sum()) for j,k in enumerate(c.c.PAIRKEYS)})


def decision(t):
    main=t["roles"]
    base=t["regular"]
    return int(all(t[k]["guided"]["both"]>=36 and
       min(t[k]["guided"][m] for m in c.c.PAIRKEYS)*5>=4*128 for k in ("roles","style"))
       and main["guided"]["both"]>=6+max(main[m]["both"] for m in ("spell","shuffled"))
       and base["guided"]["both"]+2>=base["frozen"]["both"])


def compare(nets,bundle):
    x,q,neighbor,twin,y,meta=bundle
    out={}
    for k,net in nets.items():
        normal=db.charge(net,x,q,"joint",neighbor,twin)
        z={}
        for method in VISITS:
            branch=normal if method=="joint" else db.charge(net,x,q,method,neighbor,twin)
            if method=="twin":
                assert all(torch.equal(v,own[twin]) for v,own in zip(branch,normal))
            z[method]=db.count(method,branch,normal,y,neighbor,twin)
        out[k]=z
    return out


def decide(gate,x,old):
    changes=x["guided"]
    merged={**old,**changes}
    lead=changes["joint"]["counts"]["all3"]-x["spell"]["joint"]["counts"]["all3"]
    return int(gate and db.passed(merged) and lead>=6)


def retest(h,a,i,k,p,pins,light,tiles,nets,part,gate,again):
    src=db.folder(h,a,i,k,part)
    parent=db.restart(src)
    prior=read(src/"result.json")
    assert prior["setup"]==signature(db.setup(a,i,k,part,db.parents(h,a,i,k,part)))
    eq=db.study(db.capture(h,a,i,part),db.eyes(pins,light,tiles),pins)
    assert prior["images"]==eq[-1]
    responses=compare(nets,eq)
    for mode in VISITS:
        assert responses["frozen"][mode]==prior["summary"][mode]
    score=decide(gate,responses,prior["summary"]) if part=="paper" else -1
    out=dict(views=responses,source=parent,parent=digest(p/"study.json"),passed=score)
    print(part,[(a,v["joint"]["counts"]["all3"],v["request"]["counts"]["all3"]) for a,v in responses.items()],
          score,flush=True)
    record=put(p/(part+".json"),out,again)
    if again:
        put(p/(part+"_restart.json"),dict(checked=1,record=record))


def run(h,a,i,k,part,again):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=folder(h,a,i,k)
    root=revised.folder(h,a,i,k)
    cfg=config(read(r.folder(h,a,i,k)/"settings.json"),db.restart(root))
    q=fore.folder(h,a,i,"open")
    ref=read(q/"settings.json")
    assert ref==fore.design(h,a,i,"open")
    reader,port,light,tiles=fore.optic.writer(h,a,i,"open",ref)
    pins=cell.Pins(reader.net.embedding.weight,port)
    del reader
    base=db.fit(h,a,i,k,pins,ref)["joint"]
    p.mkdir(exist_ok=True)
    put(p/"settings.json",cfg,again or part!="fit")
    if part=="fit" and not again:
        data=r.prepare(pins,course())
        labels=tag_positions(course())
        assert correct(data[0],data[2],labels[0])
        for arm in c.ARMS if i%2 else c.ARMS[::-1]:
            if not (p/(arm+".json")).exists():
                train(p,cfg,arm,data,labels)
        del data
    nets={k:r.restored(p,cfg,k) for k in c.ARMS}
    nets["frozen"]=base
    if part=="fit":
        tables={}
        proofs={}
        for panel in c.PANELS:
            data=r.prepare(pins,c.build(panel))
            outcomes={arm:r.results(net,data,"signed") for arm,net in nets.items()}
            if panel=="regular":
                assert outcomes["frozen"]==read(root/"regular_items.json")["modes"]["joint"]
            proofs[panel]=put(p/(panel+"_pairs.json"),dict(panel=panel,records=outcomes),again)
            tables[panel]={arm:totals(bits) for arm,bits in outcomes.items()}
            print(panel,[z["both"] for z in tables[panel].values()],flush=True)
        verdict=decision(tables)
        record=put(p/"study.json",dict(config=signature(cfg),panels=tables,gate=verdict,pairs=proofs,
             fits={arm:digest(p/(arm+".json")) for arm in c.ARMS}),again)
        if again:
            put(p/"restart.json",dict(verified=1,result=record))
        return
    assert part in db.DIAGNOSTICS and read(p/"restart.json")==dict(verified=1,result=digest(p/"study.json"))
    with torch.inference_mode():
        retest(h,a,i,k,p,pins,light,tiles,nets,part,read(p/"study.json")["gate"],again)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5],"--restart" in sys.argv)
