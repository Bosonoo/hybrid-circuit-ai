"""PAGEFLIP. Check the complete action prefix up to the first visible paper.

All actuator, training, timer and exam code and previously made tapes are
unchanged. The inherited 'initial' buffer includes two post-access fields.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pageflip_run import (digest,files,read,keep,config,build,opening,mark,folder,phys,
         collect,signature,fingerprint,checksum,persist,task,sim,torch,time,defaultdict)
import pageflip_run as original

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
        # The last two added cells are page identity and the post-entry vote.
        # They can only change once the header is already visible.
        light=r["initial"]
        stem=light[:24]
        upto=r["appeared"] if r["appeared"]>0 else len(tape)
        assert (r["appeared"]>0)==bool(r["sights"])
        path_proof=sim.trace(tape[:upto])
        groups[j,d,q,int(arm in ("open","fixed"))].append(
            dict(r,initial=stem,prefix=path_proof))
        receipt=digest(p)
        receipts[key]=receipt
        evidence.append(dict(j=j,draw=d,initial_page=start,q=q,arm=arm,**counts,
            prefix=path_proof,before=r["before"],view=r["visible"],answer=r["output"],motion=r["moved"],receipt=receipt,
            first_light=r["sights"][0]["picture"] if r["sights"] else "",
            last_light=r["sights"][-1]["picture"] if r["sights"] else ""))
    # No signal about the starting view or the state of the marker can arrive before entry.
    for rows in groups.values():
        a=rows[0]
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
    keep(path/"check.json",dict(code=files(("pageflip_replay",)),setup=seal))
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
