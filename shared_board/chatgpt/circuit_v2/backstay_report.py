"""BACKSTAY. Compare original, opposite, transferred and unrelated layers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backstay_run as run
import backstay_counts as counts
from backstay_run import PAIRS,CROSS,pin,read,sha,deck,NAMES
from backstay_plan import index
from cargolive_report import packet,Lexicon,judge,output
from loom_counts import rows
from postscript import view
from plainread_sources import words


def matches(target,text,roles):
    found=set(words(text))
    fields=[int(v.lower()in found)for v in target]
    distinct=[u for u in target if u.lower()not in {s.lower()for t in roles for s in t}]
    return (*fields,int(all(fields)),len(distinct),int(bool(distinct)and all(v.lower()in found for v in distinct)),
            int(any(v.lower()in found for v in distinct)))


def items(i,z,ref,lex):
    archive={(x["arm"],x["panel"],x["j"]):x for x in rows("items","halyard")
             if x["seed"]==i and x["arm"]in ("remote","layers")}
    for r,p in PAIRS:
        for a,mask in CROSS.items():
            for j in range(48,96):
                k,n=divmod(j,12)
                donor=ref["data"][str(k)][p]
                block=z["data"][str(k)][r]
                chosen=block["arms"][a]
                doc=chosen["output"]
                t=deck()[j]
                before=[packet(x,n,lex)for x in donor["prefix"]]
                candidate=packet(doc,n,lex);later=packet(chosen["follow"],n,lex)
                u=judge(candidate,later,before,(*t[:-1],{"act":run.visit(t,p)[0]}),"act")
                u["panel"]=r
                local=archive["remote",r,j]
                u["internal"]=local["internal"]
                if a in ("remote","layers"):
                    old=archive[a,r,j]
                    assert old["lexical"]==pin(doc["lexical"][n])
                    assert old["received"]==doc["tape"]["start"]and old["state"]==chosen["saved"]
                    assert all(old[k]==v for k,v in u.items())
                foreign=index(a,j)
                if a=="opposite":
                    assert foreign==j^2 and t[6][0]==deck()[foreign][6][1]
                fields=matches(deck()[foreign][6][0],candidate[0],t[6])
                donor=dict(zip(("origin_tool","origin_holder","origin_site","origin_triple","distinct",
                                "intrusion","partial"),fields,strict=True))
                traces={"mentions_"+side:matches(deck()[index(side,j)][6][0],candidate[0],t[6])[3]
                        for side in ("next","prior")}
                uid=dict(foreign=foreign,opposite=matches(t[6][1],candidate[0],t[6])[3],**donor,**traces)
                result,_=view(doc,n,lex,u)
                cells={v:row[n]for v,row in zip(NAMES,block["different"],strict=True)}
                yield dict(seed=i,arm=a,j=j,**u,**uid,**cells,mask=mask,initial=chosen["initial"],
                       same=local["same"],received=doc["tape"]["start"],state=chosen["saved"],
                       lexical=pin(doc["lexical"][n]),hidden=doc["signals"],**{v:result[v]for v in
                       ("note","first_period","five","raw_end","via_end","other_short","empty","continued")})


def report(h):
    table=dict(runs=[],items=[])
    for i in (1,2,3):
        d=run.place(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=[read(d/(a+".json"))for a in ("exam","repeat")]
        z=x["proof"]
        cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        ref,control=run.source(h,i)
        assert pin(control)==cfg['control']
        assert cfg["model"]==ref["cfg"]["model"]and cfg["code"]==run.code()
        assert cfg["seed"]==i and cfg["parent"]==pin(ref)
        data=list(items(i,z,ref,Lexicon(h,i)))
        table["items"].extend(data)
        table["runs"].append(dict(seed=i,exam=x["stamp"],repeat=sha(d/"repeat.json"),
            model=cfg["model"],parent=cfg["parent"],control=cfg["control"],scripts=pin(cfg["code"]),ticks=z["ticks"],items=pin(data),
            peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
            exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table.update(counts.comparisons(**table))
    for k,t in table.items():
        for j in range(0,len(t),480):output(f"backstay_{k}_{j//480+1:03d}.csv",t[j:j+480])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
