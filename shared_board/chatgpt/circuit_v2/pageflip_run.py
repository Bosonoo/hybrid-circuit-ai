"""PAGEFLIP. Frozen GLANCEBACK scene with one learned reinspection decision."""
from pathlib import Path
import sys
import torch
import time
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageflip_cases as task
import pageflip_cell as control
import pageflip_world as sim
import serialdesk_run as phys
from serialdesk_run import parent,keep,read,digest,files,signature,collect,fingerprint,persist,checksum
from book_train import atomic

LOCK="b6015e71ad0f6b53486eafdd4dda5c37f1b627ba5d2c82bea98edf5542e5da75"
CODE=("pageflip_cases","pageflip_cell","pageflip_run","pageflip_world","bookplate_world",
      "bookplate_cell","glanceback_cell","glanceback_build",*phys.FILES)


def folder(h,a,i):
    return h/("v2pageflip"+a+str(i))


def config(h,a,i):
    assert task.lock(dict(parent.practice()))==LOCK
    return dict(actor=a,seed=i,code=files(CODE),base=phys.spec(h,a,i),lock=LOCK,
       fit=len(task.lessons()),added=8194,independent=4097,extra=4,ridge=task.RIDGE,
       engine=str(torch.__version__),arm=list(task.ARMS))


def build(h,a,i,setup,path,again):
    meta,old,tiles=parent.construct(h,a,i)
    assert signature(meta)==setup["base"]["setup"]
    contact,n=control.fit(old["own"].port,task.lessons(),task.RIDGE)
    pt=path/"contact.pt"
    if not again and not pt.exists():
        atomic(pt,lambda f:torch.save(contact,f))
    loaded=torch.load(pt,weights_only=True,map_location="cpu")
    assert loaded.numel()==setup["added"] and torch.equal(loaded,contact)
    log=dict(weights=digest(pt),shape=list(loaded.shape),flat=parent.digest_array(contact.numpy()),
             matched=n,attempted=setup["fit"]*2)
    if again:
        assert read(path/"fit.json")==log
    keep(path/"fit.json",log)
    actors={}
    for name in task.ARMS:
        source=old["forced" if name in ("open","fixed") else "own"].desk
        actors[name]=parent.Hand(control.Navigator(source,loaded,name not in ("locked","fixed")))
    assert all(actor.net is actors["own"].net or
               actor.net.writer is actors["own"].net.writer for actor in actors.values())
    return actors,tiles


def opening(h,a,i,load=read):
    base=parent.folder(h,a,i)
    out={}
    for j,d in ((0,0),(0,1),(1,0),(1,1)):
        text,name,history,initial=phys.baseline(base,j,d,load)
        before=history.get("check")
        if before and before["record"]["opened"]==0 and before["record"]["submitted"]:
            text=before["text"]
        start=before["record"]["review"] if before and before["state"] else ""
        out[j,d]=dict(document=text,chosen=name,history=history,initial=initial,before=start)
    return out


def mark(x,j,start,q,rec,text):
    scores=task.judge(j,start,q,x["initial"],x["document"],x["chosen"],rec,text)
    return dict(**scores,available=1)


def survey(path,seal,roots,load=read,complete=True):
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
        counts=mark(x,j,start,q,r,text)
        assert counts==z["counts"]
        table[j,d,start,q,arm]=counts
        groups[j,d,q,int(arm in ("open","fixed"))].append(r)
        receipt=digest(p)
        receipts[key]=receipt
        evidence.append(dict(j=j,draw=d,initial_page=start,q=q,arm=arm,**counts,
            before=r["before"],view=r["visible"],answer=r["output"],motion=r["moved"],receipt=receipt,
            first_light=r["sights"][0]["picture"] if r["sights"] else "",
            last_light=r["sights"][-1]["picture"] if r["sights"] else ""))
    # No signal about the starting view or the state of the marker can arrive before entry.
    for rows in groups.values():
        a=rows[0]
        for b in rows:
            assert (a["before"],a["visible"],a["first"],a["initial"])==(b["before"],b["visible"],b["first"],b["initial"])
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
        if phase=="pilot" and (j!=0 or d!=0 or q not in (0,1,2)):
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
    ev,out=survey(path,seal,roots,complete=phase!="pilot")
    print(phase,len(ev),sum(x["requested"] for x in ev),sum(x["turned"] for x in ev))
    if out is not None:
        if again:
            assert read(path/"result.json")==out
        keep(path/"result.json",out)
        if again:
            keep(path/"restart.json",receipt(path,out))
        print(a,i,phase,[(x["arm"],x["inspected"],x["hit"]) for x in out["totals"]["rows"] if x["question"]=="word"],
              out["totals"]["passed"])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
