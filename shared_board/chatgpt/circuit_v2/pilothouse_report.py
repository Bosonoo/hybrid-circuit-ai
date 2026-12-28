"""PILOTHOUSE. Keep internal, unaided, exact, safety and earlier-task evidence apart."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilothouse_mask import ARMS,BITS,mask,ready,setup,cases,pin,rows
from pilothouse_marks import RATINGS
from foundry_grade import screen,short
from report import output
import pilothouse_counts as public


def utterance(x):
    q=x["reply"]
    assert q["pieces"]==len(x["ids"])==len(x["raw"])
    assert (3 in x["ids"])==q["ended"]and q["attempts"]==sum(a!=b for a,b in zip(x["ids"],x["raw"],strict=True))
    assert x["actual"]==6 and len(x["prob"])==4
    return dict(request=x["query"],before=x["before"]or "origin",after=q["state"],
            memory=x["bank"],words=q["length"],pieces=q["pieces"],stop=int(q["ended"]),
            raw=int(x["raw"][0]!=3),spoken=int(x["ids"][0]!=3),quiet=int(x["raw"]==x["ids"]==[3]),
            invalid=q["attempts"],ties=x["ties"],response=pin(q["text"]),signature=pin(x),receipt=q["stamp"],
            selected=x["order"],cue=x["rank"],site=x["site"],depth=x["depth"],logical=x["logical"],
            read=x["actual"],branch=x["routes"][0],base=int(x["base"][0]!=3),trace=pin(x["signals"]),
            confidence=round(1.e6*max(x["prob"])),quiet_drive=round(1.e6*x["quiet"]),
            route_drive=round(1.e6*x["route"]),quality=pin(x["quality"]))


def ask(old,x):
    q=x["reply"]
    if not old:return 0,0
    strict=int(q["ended"]and q["text"].strip().lower()==old.lower())
    loose=int(short((q["text"],[],q["ended"]),old))
    return strict,loose


def score(tag,x,r,pack):
    out=[];card=[];point=None
    def put(line,key,k,q,ref=None,check=None):
        a=utterance(q)
        assert a["request"]==pin(line)
        if key=="context":
            assert a["before"]==(point or "origin")
        else:assert a["before"]==(r["point"]if not k else r["forks"][key][k-1]["reply"]["state"])
        strict,loose=ask(ref,q)
        gaps=check["gap"]if check else []
        credit=int(bool(gaps)and min(gaps)>1.e-6)
        row=dict(**tag,task=r["task"],fork=r["point"],key=key,k=k,**a,
              aim=pin(ref)if ref else "none",exact=strict,loose=loose,internal=credit,
              five=int(credit and len(gaps)<=5),width=len(gaps),
              first_bad=next((j for j,v in enumerate(gaps)if v<=1.e-6),-1),
              margin=round(min(gaps)*1.e6)if gaps else 0,spelling=pin(q["internal"]),
              gap=pin(gaps))
        out.append(row)
    for k,line in enumerate(x["context"]):
        put(line,"context",k,r["context"][k])
        point=r["context"][k]["reply"]["state"]
    assert point==r["point"]
    for key,lines in x["probes"].items():
        span=r["forks"][key]
        for k,line in enumerate(lines):
            ref=None
            if key in cases.TASKS[:4]:ref=x["correct"][cases.TASKS.index(key)]
            elif k:ref=x["other"]if tag["kind"]=="route"else pack[3][tag["n"]]["foil"][2]
            put(line,key,k,span[k],ref,r["checks"].get(key))
        if key=="story":
            game=cases.deck()[x["idx"]]
            q=screen(span[0]["reply"]["text"],game[6],game[1][game[3]])
            card.append(dict(**tag,**q))
        if key=="direct":
            sig,known,ids,_,values=pack
            v,k=sig[tag["arm"],tag["n"]]
            rank=ids.get(k,0)
            bits="00000"if v=="none"else values[rank-1]if rank else known[k]
            card.append(dict(**tag,card=v,blind=rank,key=k,**dict(zip(BITS,map(int,bits),strict=True))))
    assert len(card)==1
    return out,card


def export(h,i):
    base,docs,clocks,grades=mask(h,i)
    if base["new"]:
        seal,v=RATINGS[i]
        assert base["marks"]==seal
        values=v.split()
        assert len(values)==base["new"]and all(len(k)==5 and set(k)<={"0","1"}for k in values)
    else:values=[]
    from bandstand_mask import play
    pack=(*grades,play("direct"),values)
    trials=[];games=[];ordinary=[]
    tasks={"route":cases.routes(),"old":cases.oldvisits(i)}
    for arm in ARMS:
        for kind,points in tasks.items():
            for n,(x,r)in enumerate(zip(points,docs[arm][kind],strict=True)):
                q=dict(seed=i,arm=arm,kind=kind,n=n)
                assert r["task"]==pin(x)
                lines,events=score(q,x,r,pack)
                trials.extend(lines)
                (games if kind=="route"else ordinary).extend(events)
    base.update(ratings=pin(values),exam=pin(trials),visits=pin(games),stories=pin(ordinary),timing=pin(clocks))
    return dict(models=[base],times=clocks,lines=trials,game=games,review=ordinary)


def report(h):
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        if not ready(h,i):continue
        trial=export(h,i)
        for k,v in trial.items():table[k].extend(v)
    assert table["models"]
    table.update(public.total(**table))
    for k,a in table.items():
        for j in range(0,len(a),768):
            output(f"pilothouse_{k}_{j//768+1:03d}.csv",a[j:j+768])
        assert list(rows(k,"pilothouse"))==a,k
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
