"""ECHOQUILL. Verify both raw replays and derive matched anonymous measures."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from echoquill_run import path,read,replay,scripts,sha
from echoquill_cases import pin,deck,PIN,ARMS,MODES,assignment,active,marks,Lexicon,ITEMS
from report import output
import echoquill_counts as counts


def item(i,a,j,ids,p,mode,row,lex):
    k=j%12
    bits=active(row["ids"][k])
    n=len(bits)
    assert 1<=n<=128 and (n==128 or bits[-1]==3)
    attempt=row["raw"][k]
    proposed=row["proposal"][k]
    assert len(attempt)==len(proposed)==len(row["ids"][k])
    assert all(x==-1 for x in attempt[n:]+proposed[n:])
    assert all(0<=r<4096 and 0<=v<4096 and lex.legal[v]and (r==v or not lex.legal[r])
               for r,v in zip(attempt[:n],proposed[:n],strict=True))
    assert sum(r!=v for r,v in zip(attempt[:n],proposed[:n],strict=True))==row["bad"][k]
    recorded=active(ids)
    prefix=p["period"]+1
    assert bits[:prefix]==recorded[:prefix]
    eligible=bool(p["word"])
    cut=p["start"]+1 if eligible else n
    assert proposed[:cut]==bits[:cut] and proposed[prefix:n]==bits[prefix:]
    if not eligible or mode=="sham":
        assert recorded==bits==proposed[:n]
    suffix=bits[prefix:]
    old=recorded[prefix:]
    first=next((x+1 for x,(u,v)in enumerate(zip(suffix,old))if u!=v),
               0 if len(suffix)==len(old)else min(len(suffix),len(old))+1)
    committed=sum(x!=y for x,y in zip(proposed[:prefix],bits[:prefix],strict=True))
    stop=sum(x==3 for x in proposed[:prefix])
    expected=deck()[j][2][0][0]
    subject=p["item"]
    donor=p["other"]
    name=lambda obj:sorted(ITEMS).index(obj)+1 if obj else 0
    early=bool(eligible and p["sentence"]<=2)
    score=marks(lex.decode([x for x in suffix if x>=8])if prefix else "",subject,donor,expected)
    assert int(first>0)==int(suffix!=old)
    return dict(seed=i,arm=a,mode=mode,j=j,announced=int(bool(subject)),eligible=int(eligible),
                early=int(early),sentence=p["sentence"],tool=name(subject),target=name(expected),
                alternative=name(donor),partner=j-k+p["donor"],correct=int(subject==expected),
                size=len(p["word"]),prefix=prefix,original=pin(recorded),
                protected=pin(bits[:prefix]),output=pin(bits),tail=pin(suffix),
                proposals=pin(proposed[:n]),raw=pin(attempt[:n]),ticks=n,stop=int(bits[-1]==3),
                ties=row["ties"][k],bad=row["bad"][k],overridden=committed,early_stop=stop,
                changed=int(first>0),first=first,check=row["end"],**score)


def collect(home,i,a,lex):
    d=path(home,i,a)
    x,y=[read(d/(key+".json"))for key in ("exam","repeat")]
    p=x["proof"]
    assert p==y["proof"]and p["seed"]==i and p["arm"]==a and p["deck"]==pin(deck())==PIN
    assert pin(p)==x["stamp"]==y["stamp"]and p["scripts"]==scripts()
    target=replay(home,i,a)
    assert p["model"]==target["model"]["model"]and p["source"]==pin(target)
    assert set(p["records"])==set(map(str,range(0,48,12)))
    data=[]
    for k in range(0,48,12):
        parent=target["records"][str(k)]["both"]
        raw=p["records"][str(k)]
        b=parent["branches"]["story"]
        log=b["log"]
        assert raw["opening"]==parent["origin"]and raw["normal"]==pin(log)
        src=log["tape"]["ids"]
        plan=assignment(lex,src)
        assert raw["plan"]==plan and set(raw["data"])==set(MODES)
        sham=raw["data"]["sham"]
        assert sham["end"]==b["end"]and sham["body"]==log["tape"]["end"]
        assert sham["bad"]==log["tape"]["bad"]and sham["ties"]==log["ties"]
        assert sham["raw"]==log["attempt"]and sham["ids"]==sham["proposal"]==src
        for mode in MODES:
            row=raw["data"][mode]
            for j,q in enumerate(plan):
                data.append(item(i,a,j+k,src[j],q,mode,row,lex))
    return dict(seed=i,arm=a,model=p["model"],source=p["source"],deck=p["deck"],exam=x["stamp"],
                repeat=sha(d/"repeat.json"),observed=pin(data),ticks=p["ticks"],version=pin(scripts()),
                peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])),data


def main(home):
    runs=[]
    items=[]
    for i in (1,2,3):
        for a in ARMS:
            if not (path(home,i,a)/"repeat.json").exists():continue
            run,stats=collect(home,i,a,Lexicon(home,i))
            runs.append(run)
            items+=stats
    tables=dict(runs=runs,items=items,**counts.total(runs,items))
    for k,v in tables.items():
        for j in range(0,len(v),480):output(f"echoquill_{k}_{j//480+1:03d}.csv",v[j:j+480])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]))
