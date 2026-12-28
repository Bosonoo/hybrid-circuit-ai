"""Separate the pressure on a contact from the emitted word. No private text in exported rows."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_report as old
import bobstay_counts as public
from bobstay_marks import RATINGS
from bobstay_mask import mask,ready,setup,rows,cases,pin,ASK,ARMS,prior
from report import output


def departure(a,b):
    return next((i for i,(x,y)in enumerate(zip(a,b))if x!=y),-1 if a==b else min(len(a),len(b)))


def piece_status(ids,true):
    delta=departure(ids,true)
    if delta<0:return "matched"
    if ids==[3]:return "silent"
    if delta==0:return "opening"
    if delta>=len(true)-1:return "overrun"
    if len(ids)>delta and ids[delta]==3:return "early"
    return "changed"


def inspect(tag,x,y,ref,origin):
    q=y["voice"]
    log=y["path"]
    v=old.utterance(q)
    assert v["before"]==origin
    ids=q["ids"]
    assert len(log)==len(ids)
    same=departure(ids,ref["voice"]["ids"])
    target=x["correct"][ASK.index(tag["key"])]
    exact,loose=old.ask(target,q)
    z=y["test"]
    size=z["size"]
    ok=int(min(z["gap"])>1.e-6)
    true=q["internal"][:size]
    if ok:assert z["code"]==pin(true)
    kind=piece_status(ids,true)if ok else "unknown"
    first=departure(ids,true)if ok else -2
    voltages=[]
    scale=lambda x:round(1.e6*x)
    for k,r in enumerate(log):
        a=r["logits"]
        assert len(a)==17 and len(r["echo"])==len(r["carry"])==len(r["end"])==15
        j=a.index(max(a))
        assert q["routes"][k]==j
        site=7+k if k<5 else -1
        value=a[site]if site>=0 else 0.
        same_prefix=int(same<0 or k<=same)
        prev=5+k-1 if 0<k<=5 else -1
        voltages.append(dict(**tag,step=k,winner=j,expected=site,raw=int(q["raw"][k]!=3),
                      active=int(ids[k]!=3),common=same_prefix,same_input=pin(r["echo"]),
                      win=scale(a[j]),site=scale(value),usual=scale(a[0]),stop=scale(a[1]),
                      go=scale(value-a[0])if site>=0 else 0,more=scale(value-a[1])if site>=0 else 0,
                      carry=scale(r["carry"][prev])if prev>=0 else 0,echo=scale(r["echo"][prev])if prev>=0 else 0,
                      ending=scale(r["end"][site-2])if site>=0 else 0,state=pin(r)))
    row=dict(**tag,**v,start=pin(log[0]),tokens=pin(ids),target=z["code"],size=size,known=ok,
             first=first,variant=same,reason=kind,exact=exact,loose=loose,detail=pin(voltages))
    return row,voltages


def export(h,i):
    cfg,docs,times,pack=mask(h,i)
    values=[]
    if cfg["new"]:
        stamp,bits=RATINGS[i]
        assert stamp==cfg["marks"]
        values=bits.split()
        assert len(values)==cfg["new"]and all(len(x)==5 and set(x)<={"0","1"}for x in values)
    items=[];samples=[];lines=[];game=[];review=[]
    for kind,tasks in (("route",cases.routes()),("old",cases.oldvisits(i))):
        for n,x in enumerate(tasks):
            z=docs[kind][n]
            ref=prior(h,i,kind,n)
            assert z["prior"]==pin(ref)
            tag=dict(seed=i,arm="forward",kind=kind,n=n)
            fs,card=old.score(tag,x,z["complete"],(*pack,values))
            lines.extend(fs)
            (game if kind=="route"else review).extend(card)
            if kind=="old":continue
            for key in ASK:
                vs=z["matched"][key]
                assert vs["normal"]["voice"]==ref["forks"][key][0]
                for mode in ARMS:
                    q,v=inspect(dict(seed=i,n=n,key=key,mode=mode),x,vs[mode],vs["normal"],ref["point"])
                    items.append(q)
                    samples.extend(v)
    cfg.update(ratings=pin(values),exam=pin(items),measured=pin(samples),turns=pin(lines),
             phases=pin(game),read=pin(review))
    return dict(models=[cfg],times=times,lines=lines,game=game,review=review,items=items,tape=samples)


def report(h):
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        if not ready(h,i):continue
        t=export(h,i)
        for k,v in t.items():table[k].extend(v)
    assert table["models"]
    table.update(public.total(table))
    for k,a in table.items():
        for j in range(0,len(a),768):output(f"bobstay_{k}_{j//768+1:03d}.csv",a[j:j+768])
        assert list(rows(k,"bobstay"))==a,k
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
