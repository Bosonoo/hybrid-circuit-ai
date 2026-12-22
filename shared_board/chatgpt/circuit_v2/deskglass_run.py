"""DESKGLASS. Write, inspect, append in the existing simulated editor, and replay."""
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import deskglass_cases as task
import deskglass_cell as policy
import storyglass_run as paper
import joinliner_run as earlier
from joinliner_run import (sim,source,phys,parent,signature,keep,digest,read,checksum,stamp,
                            opening,fingerprint,collect,persist)

LOCK="a4bb069d88d8bd9a9c4cc6813d3333255322c093d7080cad0e62990f2b1f27f0"
CODE=tuple(sorted(set(("deskglass_cases","deskglass_cell","deskglass_run",*earlier.CODE,*paper.CODE))))


def folder(h,a,i):
    return h/("v2deskglass"+a+str(i))


def config(h,a,i,get=read):
    assert task.lock()==LOCK and not set(task.QUESTIONS[:2]).intersection(dict(parent.practice()))
    base=source.config(h,a,i)
    ref=paper.home(h,a,i,"open")
    known=get(ref/"settings.json")
    assert known["actor"]==a and known["seed"]==i and known["lock"]==paper.LOCK
    assert get(ref/"restart.json")==paper.proof(ref)
    assert get(ref/"result.json")["fit"]==digest(ref/"fit.json")
    assert get(ref/"fit.json")["seal"]==digest(ref/"settings.json")
    lens=paper.trained.folder(h,i,paper.model(a))
    assert known["projection"]==digest(lens/"fit.json")
    assert get(lens/"restart.json")==paper.trained.verify(lens,get(lens/"fit.json"),get(lens/"result.json"))
    code=parent.files(CODE)
    assert all(code[k]==v for k,v in known["code"].items())
    return dict(actor=a,seed=i,setup=signature(base),reference=base["reference"],weights=base["weights"],
        code=code,protocol=LOCK,editor=sim.EDITOR,limit=sim.LIMIT,torch=str(torch.__version__),
        prior=digest(ref/"restart.json"),forecast=digest(ref/"fit.json"),features=known["projection"],
        border=signature(earlier.contact(i,"own").tolist()),gain=paper.cell.LEVEL,inspection="open")


def construct(h,a,i,cfg):
    family,tiles=earlier.baseline.construct(h,a,i,cfg)
    x=family["own"].desk
    y=earlier.optics.Boundary(x,earlier.contact(i,"own"))
    k=paper.model(a)
    local=paper.trained.frozen.old.restore(h,i,k).requires_grad_(False).local
    projection=torch.tensor(read(paper.trained.folder(h,i,k)/"fit.json")["heads"]["joint"]["contact"])
    forecast=read(paper.home(h,a,i,"open")/"fit.json")["fit"]
    actors={name:parent.Hand(policy.Desk(y,local,projection,forecast,name)) for name in policy.MODES}
    assert all(a.net.writer is x.net.writer for a in actors.values())
    assert len(projection)==32 and all(len(forecast[k])==16 for k in ("choose","shuffled"))
    return actors,tiles


def inspect(path,site,arm,seal,b,v,load=read):
    j,d,start,q=site
    row=task.request(j,q)
    name=task.key(site,arm)
    doc=b["document"]
    shown=task.old.offered(arm,doc,doc,v["document"])
    p=path/(name+".json")
    obj,text,tape=collect(p,row,load)
    assert obj["setup"]==seal and obj["site"]==list(site) and obj["mode"]==arm and obj["part"]=="read"
    rec=obj["record"]
    proof=rec["evidence"]
    assert rec["before"]==b["before"] and obj["source"]==checksum(shown)
    assert obj["document"]==checksum(doc)==proof["initial"] and not obj["state"]
    assert len(rec["sights"])==rec["page_calls"]<=2
    for num,t in enumerate(rec["sights"]):
        assert t["page"]==start^num and t["source"]==checksum(task.old.pg.panes(shown)[t["page"]])
    prefix=doc if rec["opened"]==0 else ""
    assert (proof["loaded"]>=0)==(rec["opened"]==0)
    assert proof["prefix"]==checksum(prefix) and proof["old"]==len(prefix)
    assert proof["displayed"]==checksum(prefix+text) and proof["present"]==len(prefix+text)
    assert proof["edits"]==len(text) and proof["kept"]==int((prefix+text).startswith(doc))
    assert proof["actual"]==checksum(doc+text if rec["opened"]==0 and rec["submitted"] else doc)
    assert proof["edits"]==rec["typed"]-rec["dropped"]-rec["delivery"].get("pending",0)
    counts=task.grade(site,arm,b,v,rec,text)
    assert counts==obj["counts"]
    pos=rec["appeared"] if rec["appeared"]>0 else rec["menu"]
    early=(rec["before"],rec["visible"],rec["first"],rec["initial"],pos,sim.trace(tape[:pos]))
    return dict(j=j,draw=d,start=start,q=q,arm=arm,**counts,question=obj["message"],
        document=obj["document"],screen=obj["source"],after=proof["actual"],answer=obj["body"],
        before=rec["before"],review=rec["review"],prefix=early[-1],tape=rec["moved"],receipt=digest(p)),early


def survey(path,seal,roots,load=read,complete=True):
    rows=[]
    pairs=[]
    sources={}
    for site in task.SITES:
        j,d,start,q=site
        b,v=roots[j,d],roots[j,1-d]
        group={}
        initial={}
        for arm in task.arms(q):
            name=task.key(site,arm)
            if not (path/(name+".json")).exists():
                assert not complete or not b["before"]
                continue
            assert b["before"]
            r,header=inspect(path,site,arm,seal,b,v,load)
            ref="own" if arm in ("own","blank","swap","timing") else "prior" if arm=="lens" else arm
            assert header==initial.setdefault(ref,header)
            if arm in ("blank","swap") and not r["file"] and "own" in group:
                assert all(r[k]==group["own"][k] for k in ("tape","answer","review"))
            if arm=="prior" and q>=5 and r["route"]!=0 and "own" in group:
                assert all(r[k]==group["own"][k] for k in ("tape","answer","review"))
            group[arm]=r
            sources[name]=r["receipt"]
            rows.append(r)
        pairs.append(task.pair(site,group))
    full=complete or all((not roots[j,d]["before"] or
        all(task.key((j,d,s,q),k) in sources for k in task.arms(q))) for j,d,s,q in task.SITES)
    result=dict(setup=seal,events=signature(rows),sources=sources,totals=task.decide(pairs),
        comparisons=signature(pairs)) if full else None
    return rows,pairs,result


@torch.no_grad()
def run(h,a,i,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("pilot","all","restart")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=config(h,a,i)
    path=folder(h,a,i)
    path.mkdir(exist_ok=True)
    seal=keep(path/"settings.json",cfg)
    actors,tiles=construct(h,a,i,cfg)
    roots=opening(h,a,i)
    replay=stage=="restart"
    clock=time.monotonic()
    if replay:
        assert (path/"result.json").is_file()
    for site in reversed(task.SITES) if replay else task.SITES:
        j,d,start,q=site
        b,v=roots[j,d],roots[j,1-d]
        if (stage=="pilot" and (j or d or start)) or not b["before"]:
            continue
        doc=b["document"]
        row=task.request(j,q)
        for arm in task.arms(q):
            p=path/(task.key(site,arm)+".json")
            if p.exists() and not replay:
                continue
            if replay:
                assert p.exists()
            carry=phys.seed(b["history"])
            assert fingerprint(carry[0])==b["before"]
            shown=task.old.offered(arm,doc,doc,v["document"])
            agent=actors.get(arm,actors["own"])
            end,updated,text,tape,r=sim.perform(agent,tiles,row,"read",carry,doc,shown,True,start)
            assert fingerprint(carry[0])==b["before"]==r["before"]
            xy,restored=sim.replay_scene(tiles,row,"read",carry[1],doc,shown,True,tape,r,text,start)
            assert restored==updated and checksum(updated)==r["evidence"]["actual"]
            if end:
                assert fingerprint(end[0])==r["review"] and xy==end[1]
            saved=persist(p,text,tape,False,end)
            counts=task.grade(site,arm,b,v,r,text)
            keep(p,dict(**saved,setup=seal,site=list(site),mode=arm,part="read",document=checksum(doc),
                source=checksum(shown),message=checksum(row["read"]),record=r,counts=counts))
        if q==7 or stage=="pilot":
            print(a,i,stage,*site,round(time.monotonic()-clock,1),flush=True)
    events,pairs,result=survey(path,seal,roots,complete=stage!="pilot")
    if stage=="pilot":
        print(len(events),[(r["q"],r["look"],r["own"],r["strict"]) for r in pairs if r["present"]][:8])
        return
    keep(path/"result.json",result)
    if replay:
        keep(path/"restart.json",stamp(path,result))
    print(len(events),[(r["own"],r["look"],r["strict"]) for r in result["totals"]["rows"]])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
