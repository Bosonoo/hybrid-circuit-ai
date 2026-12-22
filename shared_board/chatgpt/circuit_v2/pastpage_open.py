"""PASTPAGE. Recreate the opening through the whole hand. No replayed keystrokes."""
from pathlib import Path
import sys
import torch
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liveinkr_draft as transfer
import paperkeyr_run as source
from paperkeyr_run import (old,task,build2,fingerprint,perform,checksum,persist,collect,read,
                          keep,digest,restore_state,files,signature,replay_scene)
from liveink_run import cell,presets
from paperkey_cell import local,unpack,COLS

ORDER=((0,0),(0,1),(1,0),(1,1))
CONDITIONS=("intact","erased")
CODE=sorted(set((*transfer.CODE,*build2.CODE,"pastpage_open")))


def folder(h,a,i):
    return h/("v2pastpageopen"+a+str(i))


def intro(p,j,d):
    return p/("draft%d%d.json"%(j,d))


def config(h,a,i,load=read):
    p=transfer.folder(h,a,i)
    cfg=load(p/"settings.json")
    assert cfg==dict(transfer.config(h,a,i,load),torch=cfg["torch"])
    assert load(p/"restart.json")==dict(result=digest(p/"result.json"),total=512*len(transfer.METHODS))
    summary=load(p/"result.json")
    assert summary["config"]==digest(p/"settings.json")
    q=summary["results"]["matched_joint"]
    assert q["bridge"]["pilot"]==1
    return dict(actor=a,seed=i,source=digest(p/"restart.json"),course=cfg["history"],
          gate=q["bridge"],code=files(CODE),steps=list(map(list,ORDER)),scope="intro",
          capacity=cell.SLOTS,window=cell.CANDIDATE,span=cell.SPAN,torch=str(torch.__version__))


def actors(h,a,i):
    base,tiles,_=build2.construct(h,a,i,"select")
    fitted=transfer.connect(h,a,i,"select",base,"matched","joint")
    return {m:fitted["select",m] for m in ("own","deny")},tiles




def fork(original,case,width):
    # Intervention at a completed submission only. No gain, privileged
    # correction or target enters the live arm.
    assert case in CONDITIONS
    if original is None or case=="intact":
        return original
    page,cursor=original
    s=page.language
    r=s[-1][0]
    start=cell.parent.EARLIER+width
    stop=start+local.ROWS*COLS
    assert r.ndim==1 and r.numel()==stop+cell.SPAN
    assert r[stop]<0 and not r[stop+1:].any()
    y=r.clone()
    y[start:stop]=0.
    language=s[:-1]+((y,),)
    return page._replace(language=language),cursor


def audit(desk,carry,request,document):
    if carry is None:
        return dict(sealed=0,signal=0,equal=0,currents=0)
    page,_=carry
    r=page.language[-1][0]
    dim=desk.net.dim
    seen=int(r.numel()==dim+cell.SPAN)
    sealed=int(seen and bool(r[dim]<0) and not r[dim+1:].any())
    same=active=0
    if sealed:
        _,live=unpack(r[:dim],desk.slow)
        reference=presets(desk,document,request)["three"]
        same=int(all(torch.equal(x,y) for x,y in zip(reference,live,strict=True)))
        active=int(live.values.ne(0).sum())
    return dict(signal=seen,sealed=sealed,equal=same,currents=active)


def verify_one(p,setup,home,j,d,load=read):
    path=intro(p,j,d)
    row=task.c.row(j,d)
    z,s,tape=collect(path,row,load)
    assert z["setup"]==setup and z["case"]==j and z["draw"]==d and z["part"]=="intro"
    before=home/("visit%d_%d_intro.json"%(j,d))
    assert load(home/"result.json")["receipts"][before.stem]==digest(before)
    earlier,_,_=collect(before,row,load)
    m=task.metrics(z)
    r=z["record"]
    doc=s if r["opened"]==0 and r["submitted"] else ""
    name=task.c.chosen(j,s) if m["visit"] else ""
    stat=dict(j=j,draw=d,visit=m["visit"],named=int(bool(name)),written=r["ink"],
           words=len(doc.split()),ticks=r["ticks"],presses=r["presses"],applied=r["applied"],
           proposed=r["total_raw"],early=r["early"],double=r["double"],wrong=r["wrong"],
           down=r["down"],dropped=r["dropped"],complete=r["complete"],
           text_match=int(z["body"]==earlier["body"]),actions_match=int(z["tape"]==earlier["tape"]),
           body=z["body"],movement=z["tape"],reference=digest(before),proof=digest(path),
           submission=r["review"],seconds=z["elapsed"],**z["audit"])
    return dict(document=doc,name=name,ok=m["visit"],path=path,state=z["state"],before=r["review"]),stat


def inventory(p,home,load=read):
    seal=digest(p/"settings.json")
    roots={}
    records=[]
    for site in ORDER:
        path=intro(p,*site)
        if path.exists():
            roots[site],row=verify_one(p,seal,home,*site,load)
            records.append(row)
    return roots,records


def result(p,records):
    assert len(records)==4
    totals={k:sum(r[k] for r in records) for k in
            ("visit","named","text_match","actions_match","ticks","sealed","equal","wrong","down","early","double")}
    return dict(setup=digest(p/"settings.json"),drafts=records,totals=totals)


@torch.no_grad()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("pilot","all","verify")
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    home=old.folder(h,a,i)
    seal=keep(p/"settings.json",config(h,a,i))
    models,tiles=actors(h,a,i)
    actor=models["own"]
    for j,d in (ORDER[:1] if phase=="pilot" else ORDER):
        path=intro(p,j,d)
        row=task.c.row(j,d)
        page=actor.birth()._replace(rng=old.initialize(task.c.stream(i,j,d)))
        start=fingerprint(page)
        if phase!="verify" and not path.exists():
            t=time.perf_counter()
            end,doc,text,actions,r=perform(actor,tiles,row,"intro",(page,None),"")
            elapsed=time.perf_counter()-t
            assert start==r["before"]==fingerprint(page)
            entry=persist(path,text,actions,True,end)
            evidence=audit(actor.desk,end,row["intro"],doc)
            keep(path,dict(setup=seal,case=j,draw=d,part="intro",message=checksum(row["intro"]),
                 record=r,elapsed=elapsed,source=checksum(""),audit=evidence,**entry))
        z,text,actions=collect(path,row)
        r=z["record"]
        assert z["setup"]==seal and r["before"]==start
        xy,doc=replay_scene(tiles,row,"intro",None,"",actions,r,text)
        held=restore_state(path.with_suffix(".pt")) if z["state"] else None
        if held is not None:
            assert held[1]==xy and fingerprint(held[0])==r["review"]
        assert z["audit"]==audit(actor.desk,held,row["intro"],doc)
        _,stat=verify_one(p,seal,home,j,d)
        print(a,i,phase,j,d,stat["written"],stat["ticks"],stat["text_match"],
             stat["actions_match"],stat["sealed"],stat["equal"],flush=True)
    if phase!="pilot":
        _,records=inventory(p,home)
        final=result(p,records)
        if phase=="verify":
            assert read(p/"result.json")==final
        out=keep(p/"result.json",final)
        if phase=="verify":
            keep(p/"restart.json",dict(drafts=len(records),result=out))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
