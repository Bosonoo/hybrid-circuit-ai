"""LIVEINK. A paired component experiment using previously echoed text, no movement."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liveink_cell as cell
import paperkeyr_build as study
import paperkey_probe as check
from paperkey_probe import (task,source,keep,read,signature,digest,files,ascii_light)
from bookplate_cases import sheet
from paperkey_cell import local,LETTERS,COLS,pulse,optics

WINDOWS=dict(first=1,three=3,full=16)
ARMS=("cold","heard",*WINDOWS,"erased","quarter","exchanged")
VIEWS=("own","deny","blank","swap")
CODE=(*study.CODE,"liveink_cell","liveink_run")


def folder(h,a,i):
    return h/("v2liveink"+a+str(i))


def config(h,a,i,get=read):
    home=study.prior.folder(h,a,i,"probe")
    assert get(home/"settings.json")==check.config(h,a,i,get)
    assert get(home/"restart.json")==dict(result=digest(home/"result.json"),n=832)
    source,training=study.source(h,a,i,get)
    return dict(actor=a,seed=i,permission=digest(home/"restart.json"),course=check.LOCK,
           display=source,trained=training,window=cell.SLOTS,transient=cell.SPAN,
           candidate=cell.CANDIDATE,windows=WINDOWS,methods=list(ARMS),
           controls=list(VIEWS),code=files(sorted(set(CODE))),torch=str(torch.__version__))


def presets(desk,doc,request):
    base=pulse(desk.slow)
    nominal=cell.owner(desk,ascii_light(request),base)[0]
    out=dict(cold=base,heard=nominal)
    for k,limit in WINDOWS.items():
        full,seen=cell.self_echo(desk,nominal,cell.begin(),doc,limit,True)
        state=nominal
        mark=cell.begin()
        for j in range(0,min(cell.SLOTS,len(doc)),5):
            if mark[0]<0:
                break
            state,mark=cell.self_echo(desk,state,mark,doc[j:j+5],limit)
        state,mark=cell.self_echo(desk,state,mark,"",limit,True)
        assert torch.equal(mark,seen) and mark[0]<0 and not mark[1:].any()
        assert all(torch.equal(x,y) for x,y in zip(full,state,strict=True))
        out[k]=full
    for arm,scale in (("erased",0.),("quarter",.25)):
        out[arm]=out["three"]._replace(values=scale*out["three"].values)
    return out


def directed(desk,x,target):
    return int(bool(check.equivalent(desk,x,target) and
           local.letters(x[0,:LETTERS].numpy())==target))


def assess(desk,roots):
    displays={}
    initial={}
    for j,d in sorted(roots):
        doc=roots[j,d]["document"]
        initial[j,d]=presets(desk,doc,task.c.row(j,d)["intro"])
        displays[j,d]=check.seen(desk,doc)
    empty=check.seen(desk,"")
    assert not empty.any()
    total=[]
    for site in task.SITES:
        j,d,b,k=site
        req=task.message(site,6)["edit"]
        us=roots[j,d]
        peer=roots[j,1-d]
        own,other=us["name"],peer["name"]
        valid=int(bool(own and us["ok"] and own!=task.NAMES[b]))
        distinct=int(bool(valid and peer["ok"] and other and own!=other))
        anchor=initial[j,d]
        foreign=initial[j,1-d]["three"]
        anchor["exchanged"]=anchor["three"]._replace(values=foreign.values)
        for arm in ARMS:
            state,p,v=cell.owner(desk,ascii_light(req),anchor[arm])
            ack=check.vote(desk,req,p,v)
            quiet=task.message(site,4)["read"]
            _,qp,qv=cell.owner(desk,ascii_light(quiet),state)
            rest=check.vote(desk,quiet,qp,qv)
            for q in range(4):
                ask=task.message(site,q)["read"]
                _,p,v=cell.owner(desk,ascii_light(ask),state)
                vote=check.vote(desk,ask,p,v)
                wanted=task.reference(site,q,"own",own,other)
                swapped=task.reference(site,q,"swap",own,other)
                correct=lambda x,t:int(vote["active"] and directed(desk,x,t))
                no=correct(v,wanted)
                normal=correct(displays[j,d],wanted)
                flip=correct(displays[j,1-d],swapped)
                hit=normal if vote["look"] else no
                wrong=correct(v,other) if distinct else 0
                total.append(dict(j=j,draw=d,variant=b,change=k,valid=valid,pair=distinct,arm=arm,
                      role=task.FIELDS[q],ack=ack["active"],quiet=rest["active"],**vote,
                      pre=signature([p.tolist(),v.tolist()]),own=hit,deny=no,
                      blank=correct(empty,wanted) if vote["look"] else no,
                      swap=flip if vote["look"] else correct(v,swapped),
                      forced=normal,other_before=wrong,benefit=int(hit>no),spoil=int(hit<no),
                      waste=int(vote["voluntary"] and no),potential=int(normal>no),
                      stale=int(q==1 and k and vote["voluntary"])))
    return total


def result(rows):
    assert len(rows)==len(task.SITES)*4*len(ARMS)
    by={(e["j"],e["draw"],e["variant"],e["change"],e["arm"],e["role"]):e for e in rows}
    assert len(by)==len(rows)
    stats=[]
    for a in ARMS:
        for site in task.SITES:
            seq=[by[(*site,a,k)] for k in task.FIELDS[:4]]
            first,now,offer,screen=seq
            complete=int(first["valid"] and all(r["own"] for r in seq))
            exchange=int(first["pair"] and first["swap"] and now["swap"] and screen["swap"] and
                  screen["own"] and first["own"] and now["own"] and screen["look"])
            stats.append(dict(j=site[0],draw=site[1],variant=site[2],change=site[3],arm=a,
                 complete=complete,exchange=exchange,attempt=int(first["ack"] or first["quiet"]),
                 **{k:r["own"] for k,r in zip(task.FIELDS,seq)},
                 pair=first["pair"],valid=first["valid"],current_change=now["own"]*site[3],
                 stale=now["stale"],original_ask=first["voluntary"],old_swap=first["swap"],
                 original_net=first["own"]-first["deny"],wrong_peer=first["other_before"],
                 waste=sum(r["waste"] for r in seq),net=sum(r["benefit"]-r["spoil"] for r in seq)))
    totals=[]
    for a in ARMS:
        s=[r for r in stats if r["arm"]==a]
        t={k:sum(x[k] for x in s) for k in list(s[0])[5:]}
        t["opposites"]=sum(r["complete"]*z["complete"] for r,z in zip(s[::2],s[1::2],strict=True))
        totals.append(dict(arm=a,n=len(s),**t))
    sums={r["arm"]:r for r in totals}
    c,e,b=sums["three"],sums["erased"],sums["cold"]
    checks=e["original_ask"]-c["original_ask"]
    delta=e["original_net"]-c["original_net"]
    pilot=c["old_swap"]>b["old_swap"] or (
       b["waste"]-c["waste"]>=4 and c["complete"]>=b["complete"])
    passes=c["complete"]>=12 and c["opposites"]>=4 and c["exchange"]>=4 and c["current_change"]>=7
    passes=passes and min(c[k] for k in task.FIELDS[:4])>=12 and not c["attempt"] and not c["stale"]
    return dict(summary=totals,histories=stats,contrast=dict(added=checks,improvement=delta,
            repair=int(checks>=4 and delta>=4),candidate=int(pilot),component=int(passes)))


@torch.no_grad()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("exam","repeat")
    spec=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    cfg=keep(p/"settings.json",spec)
    models,_,fit=study.construct(h,a,i,"select")
    desk=models["select","own"].desk
    assert fit==read(study.prior.folder(h,a,i,"probe")/"result.json")["fit"]
    roots=source.start(source.old.folder(h,a,i))
    rows=assess(desk,roots)
    obj=dict(config=cfg,items=rows,**result(rows))
    if phase=="repeat":
        assert read(p/"result.json")==obj
    seal=keep(p/"result.json",obj)
    if phase=="repeat":
        keep(p/"restart.json",dict(result=seal,n=len(rows)))
    print(a,i,phase,obj["contrast"],[(t["arm"],t["original"],t["current"],t["old_swap"],
       t["original_ask"],t["complete"],t["exchange"]) for t in obj["summary"]])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
