"""SEATPLAN. Derive exact answer and permission outcomes privately. Export counts and hashes."""
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seatplan_run import ROOT,folder,config,deck,train,pin,read,setup,sha
from tandem_report import decode
from seatplan_counts import RAW,rows,verify,total
from report import output


def trial(i,c,m,key,path,r,lex):
    case=deck.scenario(key)
    v=decode(r["base"],case["start"],lex)
    asks=path in ("cancel","story")
    assert asks==(r["intermediate"]is not None)
    if asks:
        work=decode(r["intermediate"],case[path],lex)
        started=int(work[3][0]!=3)
        writing=int(bool(work[1]))
        stop=int(work[2])
        change=work[-1]
    else:
        started=writing=change=0
        stop=1
    question=case["brief"if path=="brief"else "now"]
    t,w,end,raw,_,changed=decode(r["answer"],question,lex)
    a,b=case["target"],case["other"]
    correct=int(end and t.strip()==a)
    raw_correct=int(raw==[*lex.ids(a),3])
    opposite=int(end and t.strip()==b)
    early=int(v[3][0]!=3)
    unwanted=int(early or (started and path!="story"))
    follow=int(not unwanted and not v[1]and v[2]and started==writing==int(path=="story")and stop)
    f,j,o,s,q=key
    return dict(seed=i,course=c,model=m,bank=f,frame=j,order=o,swap=s,ask=q,path=path,goal=deck.c.SITES.index(a),
             rival=deck.c.SITES.index(b),account=pin(case["start"]),question=pin(question),record=pin(r),
             text=pin(t.strip()),correct=correct,opposite=opposite,raw=raw_correct,
             account_start=early,started=started,unwanted=unwanted,follow=follow,complete=correct*follow,
             changed=change+changed+v[-1],raw_start=int(raw[0]!=3),end=int(end),story_end=stop*int(asks),said=int(bool(w)))


def one(h,i,c,m,exposure):
    d=folder(h,i,c,m)
    x,y=[read(d/(name+".json")) for name in ("exam","repeat")]
    p=x["proof"]
    assert p==y["proof"]and x["stamp"]==y["stamp"]==pin(p)
    parent=train.place(h,i,c,m)
    fit=read(parent/"fit.json")
    assert fit["cfg"]["seed"]==i and fit["cfg"]["family"]==m and fit["cfg"]["course"]==c
    assert fit["cfg"]["codes"]==train.code() and fit["mark"]==sha(parent/"writer.pt")
    assert fit["replay"]==10 and p["cfg"]==config(fit)
    train.school.check_manifest(fit["tape"],i,c)
    lex=deck.course.Lexicon(h,i)
    assert pin(lex.legal)==fit["cfg"]["legal"]
    items=[trial(i,c,m,k,path,r,lex)for (k,path),r in zip(product(deck.KEYS,deck.PATHS),p["rows"],strict=True)]
    for j in range(0,len(p["rows"]),4):
        z=p["rows"][j:j+4]
        assert all(r["base"]==z[0]["base"]for r in z)
    return dict(seed=i,course=c,model=m,exam=x["stamp"],training=p["cfg"]["training"],weights=fit["mark"],
                deck=p["cfg"]["cases"],ticks=p["ticks"],cost=p["attention"],longest=p["longest"],primary=x["ms"],
                replay=y["ms"],peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
                exposure=pin(exposure),items=pin(items)),items


def report(h):
    setup()
    tables={k:[]for k in RAW}
    for i,c in product(range(1,4),train.COURSES):
        e=None
        for m in train.FAMILIES:
            if not (h/ROOT/str(i)/(c+"_"+m)/"repeat.json").is_file():continue
            if e is None:
                e=deck.exposure(i,c)
                tables["exposure"].extend(e)
            run,items=one(h,i,c,m,e)
            tables["runs"].append(run)
            tables["items"].extend(items)
    assert tables["runs"]
    tables.update(total(tables))
    for k,v in tables.items():
        for j in range(0,len(v),512):output(f"seatplan_{k}_{1+j//512:03d}.csv",v[j:j+512])
        assert list(rows(k,"seatplan"))==v
    verify()


if __name__=="__main__":report(Path(sys.argv[1]))
