"""CARTPATH. Verify replay and decode only the disposable examiner branches."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cartpath_counts as checks
import cartpath_run as run
from cartpath_run import prefix,deck,ARMS,read,sha,pin,LIMIT,CONF
from switchplate_live_report import Lexicon,output


def extract(v,n,lex,z,k):
    injected=list(lex.ids(prefix(z,k)))
    pre=len(injected)
    seq,raw,allowed=[v[name][n]for name in ("ids","attempt","decision")]
    issued=[x for x in seq if x>=0]
    m=len(issued)
    assert len(seq)==len(raw)==len(allowed)<=LIMIT and m>pre
    assert seq==issued+[-1]*(len(seq)-m)and 3 not in issued[:-1]
    assert issued[:pre]==injected and seq[pre:]==allowed[pre:]
    assert all((y==x or not lex.legal[y])and lex.legal[x]and 0<=x<4096 and 0<=y<4096
        for x,y in zip(allowed[:m],raw[:m],strict=True))
    assert raw[m:]==allowed[m:]==seq[m:]
    end=issued[-1]==3
    assert end or m==LIMIT
    ids=issued[:-1]if end else issued
    assert all(v>=8 for v in ids)
    invalid=sum(not lex.legal[u]for u in raw[pre:m])
    valid=int(end and not invalid)
    row=checks.classify(lex.decode(ids),z,k,end,invalid)
    return dict(tape=pin(ids),attempt=pin(raw[:m]),suffix=pin(issued[pre:]),prefix=pre,
                attempted=m,released=m-pre,valid=valid,**row)


def records(i,lex,z,ref):
    for b in range(4,8):
        p=z["data"][str(b)]["replies"]
        run.compare(p["free"],ref["data"][str(b)]["cases"]["split"])
        for k in ARMS:
            branch=p[k]
            values=deck()[12*b:12*b+12]
            assert branch["prefix"]==pin([lex.ids(prefix(x,k))for x in values])
            for n,x in enumerate(values):
                yield dict(seed=i,arm=k,j=b*12+n,goal=x[1][x[3]],**extract(branch,n,lex,x,k))


def report(h):
    table=dict(runs=[],items=[])
    for i in (1,2,3):
        d=run.place(h,i)
        if not (d/"repeat.json").exists():continue
        a,b=[read(d/(q+".json"))for q in ("exam","repeat")]
        z=a["proof"]
        assert z==b["proof"]and pin(z)==a["stamp"]==b["stamp"]
        src=run.confirm(h,i)
        cfg=z["cfg"]
        assert cfg["seed"]==i and cfg["code"]==run.code()and cfg["source"]==pin(src)and cfg["draft"]==CONF
        data=list(records(i,Lexicon(h,i),z,src))
        table["items"].extend(data)
        table["runs"].append(dict(seed=i,items=pin(data),source=cfg["source"],model=cfg["model"],
            draft=CONF,scripts=pin(cfg["code"]),ticks=z["ticks"],exam=a["stamp"],repeat=sha(d/"repeat.json"),
            temp=max(a["temp"],b["temp"]),peak=max(a["peak"],b["peak"]),
            exam_ms=round(a["seconds"]*1000),repeat_ms=round(b["seconds"]*1000)))
    table.update(checks.total(**table))
    for k,data in table.items():
        for j in range(0,len(data),384):output(f"cartpath_{k}_{j//384+1:03d}.csv",data[j:j+384])
    checks.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
