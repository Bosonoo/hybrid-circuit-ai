"""PAGEFLIPR. Positional supervision is confined to fitting within an accessed document."""
from pathlib import Path
import sys
import time
import torch
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageflip_replay as earlier
import pageflipr_cases as task
import pageflipr_cell as control
import typefocus_exam as trace
from pageflip_run import (phys,sim,parent,signature,read,files,keep,atomic,digest,opening,checksum,
              persist,collect,fingerprint)

LOCK="72fd36655e90dff5a4171b65812e8561f40bd371d8d881ff39d47204080378be"
CODE=("pageflipr_cases","pageflipr_cell","pageflipr_run","pageflip_replay","typefocus_exam",*earlier.original.CODE)


def folder(h,a,i):
    return h/("v2pageflipr"+a+str(i))


def reason(h):
    # Eligibility was decided in advance on the first large writer. The remaining
    # fits must use the same intervention regardless of their individual scores.
    p=trace.folder(h,"onceballadlarge",1)
    assert read(p/"restart.json")==dict(replay=digest(p/"result.json"))
    y=read(p/"result.json")
    assert trace.check(y["events"],y["reads"])==y["totals"]
    subset=[v for v in y["totals"]["rows"] if v["field"] in ("head","tail")]
    totals=lambda arm,key:sum(r[key] for r in subset if r["mode"]==arm)
    assert totals("first","answer")>=12 and totals("raw","present_side")>=12
    assert totals("raw","answer")<6
    return digest(p/"restart.json")


def config(h,a,i):
    assert task.lock(parent.practice())==LOCK
    p=earlier.folder(h,a,i)
    assert read(p/"settings.json")==earlier.config(h,a,i)
    assert read(p/"restart.json")==earlier.receipt(p,read(p/"result.json"))
    return dict(actor=a,seed=i,setup=digest(p/"settings.json"),base=digest(p/"restart.json"),
          trigger=reason(h),code=files(CODE),lock=LOCK,practice=len(task.training(parent.practice())),
          active=390,added=145*33,state=0,ridge=task.RIDGE,gain=task.GAIN,seed_order=task.SEED,
          torch=str(torch.__version__))


def build(h,a,i,setup,path,again):
    p=earlier.folder(h,a,i)
    params,old,tiles=parent.construct(h,a,i)
    assert signature(params)==read(p/"settings.json")["base"]["setup"]
    table=p/"contact.pt"
    assert digest(table)==read(p/"fit.json")["weights"]
    turn=torch.load(table,map_location="cpu",weights_only=True)
    engine=old["own"].desk
    current,counts=control.fit(engine.word,engine.net.writer.pins,task.training(parent.practice()))
    where=path/"address.pt"
    if not again and not where.exists():
        atomic(where,lambda f:torch.save(current,f))
    fitted=torch.load(where,map_location="cpu",weights_only=True)
    assert fitted.shape==(2,145,33) and torch.equal(current,fitted)
    doc=dict(file=digest(where),arrays=[parent.digest_array(v.numpy()) for v in fitted],
             hits=counts,total=setup["practice"],codes=setup["added"])
    if again:
        assert read(path/"fit.json")==doc
    keep(path/"fit.json",doc)
    actors={}
    for mode in task.ARMS:
        delta=None if mode=="base" else fitted[int(mode=="shuffle")]
        actors[mode]=parent.Hand(control.Place(engine,turn,mode!="locked",delta))
    assert all(x.net.writer is actors["base"].net.writer for x in actors.values())
    return actors,tiles


def mark(x,j,start,q,rec,text):
    scores=task.judge(j,start,q,x["initial"],x["document"],x["chosen"],rec,text)
    return dict(**scores,available=1)


def survey(path,seal,roots,prior,load=read,complete=True):
    table={}
    evidence=[]
    receipts={}
    groups=defaultdict(list)
    for j,d,start,q,arm in task.EDGES:
        x=roots[j,d]
        key=task.name(j,d,start,q,arm)
        p=path/(key+".json")
        if not x["before"]:
            assert not p.exists()
            continue
        if not p.exists():
            assert not complete
            continue
        m=task.row(j,q)
        z,text,tape=collect(p,m,load)
        r=z["record"]
        assert (z["j"],z["d"],z["start"],z["q"],z["arm"])==(j,d,start,q,arm)
        assert z["setup"]==seal and r["before"]==x["before"] and z["source"]==checksum(x["document"])
        assert r["ticks"]<=phys.EDITOR+360 and r["delivery"]["draws"]<=phys.LIMIT
        assert not z["state"] and z["part"]=="read"
        assert all(t["page"]==(start^idx) and t["source"]==checksum(task.panes(x["document"])[t["page"]])
                   for idx,t in enumerate(r["sights"]))
        if q<5:
            source_name=task.name(j,d,start,q,"own")
            loc=prior/(source_name+".json")
            previous=load(loc)
            prior_r=previous["record"]
            assert prior_r["before"]==r["before"] and prior_r["visible"]==r["visible"]
            if arm=="base":
                assert r==prior_r and previous["body"]==z["body"]
        counts=mark(x,j,start,q,r,text)
        assert counts==z["counts"]
        table[j,d,start,q,arm]=counts
        # The last two added cells are page identity and the post-entry vote.
        # They can only change once the header is already visible.
        light=r["initial"]
        stem=light[:24]
        upto=r["appeared"] if r["appeared"]>0 else len(tape)
        assert (r["appeared"]>0)==bool(r["sights"])
        path_proof=sim.trace(tape[:upto])
        groups[j,d,q,-1].append(
            dict(r,initial=stem,prefix=path_proof))
        groups[j,d,q,start].append(dict(r,prefix=sim.trace(tape[:r["menu"]]),variant=arm))
        receipt=digest(p)
        receipts[key]=receipt
        evidence.append(dict(j=j,draw=d,initial_page=start,q=q,arm=arm,**counts,
            prefix=path_proof,before=r["before"],view=r["visible"],answer=r["output"],motion=r["moved"],receipt=receipt,
            first_light=r["sights"][0]["picture"] if r["sights"] else "",
            last_light=r["sights"][-1]["picture"] if r["sights"] else ""))
    # No signal about the starting view or the state of the marker can arrive before entry.
    for (_,_,_,initial),rows in groups.items():
        a=rows[0]
        if initial>=0:
            # Readout only. Even through the second release, all three learned /
            # base / shuffled variants must see and execute the same menu path.
            for b in rows:
                if b["variant"] not in ("locked","opposite"):
                    assert (b["sights"],b["prefix"],b["choice"])==(a["sights"],a["prefix"],a["choice"])
            continue
        for b in rows:
            assert (a["before"],a["visible"],a["first"],a["initial"])==(b["before"],b["visible"],b["first"],b["initial"])
            assert a["prefix"]==b["prefix"]
            if a["first"]!=3:
                assert a["moved"]==b["moved"] and a["output"]==b["output"]
            else:
                assert a["appeared"]==b["appeared"]
    if not complete:
        return evidence,None
    assert table
    for key in task.EDGES:
        if key not in table:
            table[key]=dict.fromkeys(next(iter(table.values())),0)
    result=dict(setup=seal,sources=receipts,fit=digest(path/"fit.json"),
                rows=signature(evidence),totals=task.summary(table))
    return evidence,result


def receipt(p,result):
    return dict(result=digest(p/"result.json"),events=len(result["sources"]),totals=signature(result["totals"]))


@torch.no_grad()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("pilot","all","restart")
    path=folder(h,a,i)
    path.mkdir(exist_ok=True)
    again=phase=="restart"
    cfg=config(h,a,i)
    seal=keep(path/"settings.json",cfg)

    actors,tiles=build(h,a,i,cfg,path,again)
    roots=opening(h,a,i)
    t=time.monotonic()
    # Pilot covers both starting views on the same draft and both opposite goals.
    for idx,(j,d,start,q,arm) in enumerate(task.EDGES[::-1] if again else task.EDGES,1):
        if phase=="pilot" and (j!=0 or d!=0 or q not in (0,1,5,8)):
            continue
        x=roots[j,d]
        target=path/(task.name(j,d,start,q,arm)+".json")
        if not x["before"] or (not again and target.exists()):
            continue
        if again:
            assert target.exists()
        carry=phys.seed(x["history"])
        assert fingerprint(carry[0])==x["before"]
        doc=x["document"]
        ask=task.row(j,q)
        end,paper,text,tape,rec=sim.perform(actors[arm],tiles,ask,"read",carry,doc,start,arm=="opposite")
        assert rec["before"]==x["before"]==fingerprint(carry[0])
        xy,result=sim.replay_scene(tiles,ask,"read",carry[1],doc,tape,rec,text,start,arm=="opposite")
        assert paper==result
        if end is not None:
            assert end[1]==xy and fingerprint(end[0])==rec["review"]
            assert torch.equal(end[0].language[-2][0][:,:16*192],carry[0].language[-2][0][:,:16*192])
        record=persist(target,text,tape,False,end)
        keep(target,dict(**record,j=j,d=d,start=start,q=q,arm=arm,part="read",message=checksum(ask["read"]),
             source=checksum(doc),record=rec,setup=seal,counts=mark(x,j,start,q,rec,text)))
        if idx%20==0:
            print(a,i,phase,idx,round(time.monotonic()-t,1),flush=True)
    ev,out=survey(path,seal,roots,earlier.folder(h,a,i),complete=phase!="pilot")
    print(phase,len(ev),sum(x["requested"] for x in ev),sum(x["turned"] for x in ev))
    if out is not None:
        if again:
            assert read(path/"result.json")==out
        keep(path/"result.json",out)
        if again:
            keep(path/"restart.json",receipt(path,out))
        print(a,i,phase,[(x["arm"],x["inspected"],x["hit"]) for x in out["totals"]["rows"] if x["question"] in ("word","extra")],
              out["totals"]["passed"])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
