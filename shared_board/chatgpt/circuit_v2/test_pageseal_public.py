"""PAGESEAL. Recompute every contrast and cross-check unmodified visits."""
from pathlib import Path
from collections import defaultdict
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

POS=("story","pause","art")
PAIR=("page","echo","both","other")
MEASURES="visible submitted delivery right passed marks fields held attempts rawpress offer saw broad same accept match found alter".split()


def aggregate(t):
    defs={}
    for r in t["runs"]:
        i=r["seed"]
        assert i not in defs and i in (1,2,3)
        defs[i]=r
    items=defaultdict(dict)
    for x in t["rows"]:
        i=x["seed"]
        assert i in defs
        stage=x["stage"]
        assert x["panel"]in ("earlier","paired")and 0<=x["case"]<8 and stage in POS
        assert x["kind"]in ("usual","say")+(PAIR if stage=="art"else())
        key=i,x["panel"],x["case"],stage
        g=items[key]
        assert x["kind"]not in g
        g[x["kind"]]=x
        assert all(re.fullmatch(r"[0-9a-f]{64}",x[k])for k in ("actions","checkpoint","source","issued","sent","record"))
        assert x["accept"]<=x["saw"]<=x["offer"]
        assert x["same"]<=x["offer"]and x["match"]<=x["found"]
        assert x["raw"]in (-1,0,1,2)
        assert x["delivery"]<=x["submitted"]and x["right"]<=x["has_name"]
        assert x["passed"]==int(x["visible"]and x["edge"]==x["accepted"]==1 and x["reason"]!="time"
            and not x["blocked"]and x["right"]and x["delivery"])
        if x["kind"]!="usual"and x["raw"]>=0:assert x["mode"]==1
    for key,g in items.items():
        assert set(g)==set(("say","usual")+(PAIR if key[-1]=="art"else()))
        assert len({x["checkpoint"]for x in g.values()})==1
        for k in ("raw","donor","source","has_name","name","index"):
            assert len({x[k]for x in g.values()})==1
        if g["say"]["raw"]==1:assert {**g["usual"],"kind":"say"}==g["say"]
        if key[-1]=="art":
            for a,b in [("usual","say"),("say","echo"),("page","both"),("page","other")]:
                assert g[a]["documents"]==g[b]["documents"]
            for a,b in [("usual","say"),("say","page"),("echo","both")]:
                assert g[a]["echo"]==g[b]["echo"]
            if g["other"]["donor"]>=0:
                assert g["other"]["donor"]!=key[2]and g["other"]["echo"]!=g["both"]["echo"]
    for i,r in sorted(defs.items()):
        assert sum(x["elapsed"]for x in t["rows"]if x["seed"]==i)==r["steps"]
        for panel in ("earlier","paired","all"):
            vals={}
            for stage in POS:
                common=[g for (s,f,k,z),g in items.items()if s==i and (panel=="all"or f==panel)and z==stage]
                for a in ("usual","say")+(PAIR if stage=="art"else()):
                    ref="usual"if a in ("usual","say")else"say"
                    rows=[g[a]for g in common]
                    totals={k:sum(x[k]for x in rows)for k in MEASURES}
                    rec=dict(seed=i,panel=panel,stage=stage,kind=a,n=16 if panel=="all"else 8,count=len(rows),
                        wrong=sum(x["raw"]!=1 for x in rows),wrote=sum(bool(x["marks"])for x in rows),
                        candidates=sum(x["donor"]>=0 for x in rows),
                        donors=len({(x["panel"],x["donor"])for x in rows if x["donor"]>=0}),
                        repairs=sum(g[a]["passed"]>g[ref]["passed"]for g in common),
                        spoils=sum(g[a]["passed"]<g[ref]["passed"]for g in common),
                        harm=sum(any(g[a][k]>g[ref][k]for k in ("marks","fields"))for g in common),**totals)
                    vals[stage,a]=rec
                    t["panels"].append(rec)
            if panel!="all":continue
            story,pause,art=[vals[x,"usual"]["passed"]for x in POS]
            say,page,echo,both,other=[vals["art",x]["passed"]for x in ("say",)+PAIR]
            main=vals["art","both"]
            delta=both-max(page,echo,other)
            safe=int(not main["harm"]and main["spoils"]<=1)
            # Require distinct unrelated records on every scored substitution.
            proper=int(main["candidates"]==main["count"])
            screen=int(both-say>=4 and delta>=3 and safe and proper)
            t["decision"].append(dict(seed=i,story=story,pause=pause,art=art,say=say,page=page,echo=echo,both=both,
                other=other,corrected=say-art,harm=main["harm"],lost=story-pause,delta=delta,
                repairs=main["repairs"],spoils=main["spoils"],proper=proper,screen=screen))


def check():
    assert not sys.flags.optimize
    read=lambda k:list(table("pageseal",k))
    t=defaultdict(list)
    for k in ("runs","rows"):t[k]=read(k)
    aggregate(t)
    for k in ("panels","decision"):assert read(k)==t[k]
    runs={x["seed"]:x for x in table("homeport","runs")if x["arm"]=="off"}
    for x in t["runs"]:
        p=runs[x["seed"]]
        assert p["policy"]==x["policy"]and p["exam"]==x["parent"]and p["replay"]==x["again"]
    actual={(x["seed"],x["panel"],x["case"],x["branch"]):x for x in table("homeport","turns")if x["arm"]=="off"}
    for x in t["rows"]:
        if x["kind"]!="usual"or x["stage"]=="pause":continue
        y=actual[x["seed"],x["panel"],x["case"],"name"if x["stage"]=="story"else"return"]
        for a in ("actions","attempts","visible","marks","passed","elapsed","fields","submitted"):
            assert x[a]==y[a],a
    print("PAGESEAL",len(t["runs"]),len(t["rows"]),t["decision"])


if __name__=="__main__":check()
