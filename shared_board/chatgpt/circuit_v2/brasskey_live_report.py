"""BRASSKEYLIVE. Seal free responses, compare to prior batch one and expose no text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paperclip_measure import score,intended
from paperclip_cases import tasks,pin,deck,transfer
from brasskey_live_cases import ARMS,batches,seal
from brasskey_live import code,place,sha,read,rows
from paperclip_run import folder as singles
from switchplate_live_report import output,Lexicon
from foundry_grade import screen
import brasskey_live_counts as public


def individual(story,n):
    seq=story["tape"]["ids"][n]
    y=[w for w in seq if w>=0]
    m=len(y)
    assert 0<m<=128 and y+[-1]*(len(seq)-m)==seq
    attempt,roles=[story[q][n]for q in ("attempt","routes")]
    assert all(u==-1 for u in attempt[m:]+roles[m:])and all(0<=u<4096 for u in attempt[:m])
    assert all(0<=v<17 for v in roles[:m])and all(v>=8 for v in y[:-1])
    return dict(tape=dict(ids=[y],bad=[story["tape"]["bad"][n]]),attempt=[attempt[:m]],routes=[roles[:m]])


def serial(h,i,p,j,a):
    d=singles(h,i)
    if a not in ("full","forward"):return None
    v="present"if a=="full"else a
    x,y=(read(d/f"{phase}_{v}_{p}_{j}.json")for phase in ("exam","repeat"))
    assert x["proof"]==y["proof"]and pin(x["proof"])==x["stamp"]==y["stamp"]
    return x["proof"]["turns"]


def grade(lex,p,t,k,data,n,baseline=None):
    rec=data["record"]
    v=individual(rec,n)
    y=v["tape"]["ids"][0]
    role,text=intended(p,t,k)
    ready=0
    if role>=2:
        target=[*lex.ids(text),3]
        pos=(role-2)*5
        ready=int(rec["lexical"][n][pos:pos+len(target)]==target)
    ev=score(p,t,k,dict(ready=ready,short=int(role>=2)),v,lex)
    mapped=raw=routes=-1
    if baseline is not None:
        before=individual(baseline[k]["record"],0)
        mapped=int(before["tape"]["ids"]==v["tape"]["ids"])
        raw=int(before["attempt"]==v["attempt"])
        routes=int(before["routes"]==v["routes"])
    scores=dict(facts=0,need=0,use=0,effect=0,matching=0)
    if p in ("split","return")and role==0:
        if p=="split":
            u=deck()[t["index"]]
            roles,goal=u[6],u[1][u[3]]
        else:
            u=transfer()["cross"][t["index"]]
            roles,goal=u[7],u[5][u[2]]
        words=lex.decode(y[:-1]if y[-1]==3 else y)
        visit=screen(words,roles,goal)
        scores={q:visit[q]for q in scores}
    return dict(name=t["turns"][k][0],cue=pin(t["turns"][k][1]),role=role,ready=ready,
           preference=rec["choice"][n],address=rec["location"][n],signals=pin(rec["lexical"][n]),
           batch_state=data["state"],attempt=pin(v["attempt"][0]),routes=pin(v["routes"][0]),
           mapped=mapped,unmasked=raw,path=routes,**ev,**scores)


def extract(h,i,a,lex,baseline=True):
    d=place(h,i,a)
    x,y=(read(d/f"{phase}.json")for phase in ("exam","repeat"))
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
    cfg=z["info"]
    assert cfg["code"]==code()and cfg["seed"]==i and cfg["arm"]==a and cfg["cohort"]==seal(i)
    assert cfg["coupling"]==("full"if a in ("full","forward")else"linked")
    assert cfg["forward"]==int(a in ("forward","joint","posts"))and cfg["relative"]==int(a=="posts")
    out=[];duplicates=[]
    for g,(p,ids,m,nt)in zip(z["visits"],batches(i),strict=True):
        assert (g["panel"],g["ids"],g["take"],len(g["turns"]))==(p,list(ids),m,nt)
        v=tasks(i,p)
        for k,rec in enumerate(g["turns"]):
            assert rec["cue"]==pin([v[j]["turns"][k][1]for j in ids])
            assert len(rec["copies"])==len(ids)-m
            for lane,(j,t,sp,raw,via,pref,first,second,w,mx,my,mw)in enumerate(rec["copies"],m):
                assert j==lane and t==lane%m and ids[lane]==ids[t]
                duplicates.append(dict(seed=i,arm=a,panel=p,j=ids[t],k=k,lane=j,original=t,
                       text=sp,attempt=raw,route=via,spell=pref,first=first,second=second,third=w,
                       max1=repr(mx),max2=repr(my),max3=repr(mw)))
        for n,j in enumerate(ids[:m]):
            old=serial(h,i,p,j,a)if baseline else None
            for k,rec in enumerate(g["turns"]):
                out.append(dict(seed=i,arm=a,panel=p,j=j,k=k,**grade(lex,p,v[j],k,rec,n,old)))
    fields=dict(seed=i,arm=a,pack=cfg["source"],model=cfg["model"],parent=cfg["original"],count=cfg["language"],
            source=pin(code()),cohort=cfg["cohort"],steps=z["ticks"],items=pin(out),copies=pin(duplicates),
            exam=x["stamp"],repeat=sha(d/"repeat.json"),ms=round(1000*x["seconds"]),again=round(1000*y["seconds"]))
    return fields,out,duplicates


def report(h):
    table=dict(runs=[],items=[],copies=[])
    previous={r["seed"]for r in rows("runs","paperclip")}
    for i in (1,2,3):
        if i not in previous or not all((place(h,i,a)/"repeat.json").exists()for a in ARMS):continue
        lex=Lexicon(h,i)
        for a in ARMS:
            row,records,duplicates=extract(h,i,a,lex)
            table["runs"].append(row)
            table["items"].extend(records)
            table["copies"].extend(duplicates)
    table.update(public.total(**table))
    for k,v in table.items():
        for j in range(0,len(v),512):output(f"brasskeylive_{k}_{j//512+1:03d}.csv",v[j:j+512])
    public.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
