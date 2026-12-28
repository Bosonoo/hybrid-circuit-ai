"""PAVILION. Recount the paired effects from small public records without a neural runtime."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pavilion_cases import ARMS,PANELS,NEGATIVE,WORD,OLD,READ,PAIRS,deck,pin,lines,seal
from loom_counts import buckets,rows
from sparekey_live_counts import grouped
from switchplate_counts import changed

FILES=("runs","items","prior","orders")
COLUMNS=("ready","internal","body","leading","speech","nameonly","facts","need","use","effect","finish",
         "matching","strict","quiet","ok","later","whole","wrong","bad","invalid")
ACTIVE=tuple(p for p in PANELS if p not in (*NEGATIVE,"ask"))
COMPARE=(("parent","wire"),("wire","range"),("parent","range"),("parent","command"),("range","both"),
         ("command","both"),("parent","both"))
FROZEN=("prompt","response","attempt","internal","post","whole","ready","facts","need","use","effect","quiet","later","raw")


def table(study,name="runs",condition=None):
    return [v for v in rows(name,study)if condition is None or v["arm"]==condition]


def paired(block,key):
    return [dict(whole=int(x[key]and y[key]))for l,r in PAIRS for x,y in zip(block[l],block[r],strict=True)]


def groups(g):
    return sum(all(v["whole"]for v in g[k:k+4])for k in range(0,48,4))


def total(runs,items,prior,orders):
    assert runs
    groups0=[buckets(u,"seed","arm")for u in (items,prior,orders)]
    assert all(len(u)==len(runs)for u in groups0)
    parent={v["seed"]:v for v in table("plotpoint",condition="branch")}
    phrase={v["seed"]:v for v in table("phrasing")}
    ref={(v["seed"],v["panel"],v["j"]):v for v in table("plotpoint","items","branch")if v["j"]>=48 and v["panel"]in OLD}
    control={(v["seed"],v["arm"],v["j"]):v for v in table("phrasing","items")if v["arm"]in WORD.values()}
    older=buckets(table("plotpoint","prior","branch"),"seed")
    cancels=buckets([r for r in table("plotpoint","orders","branch")if r["phase"]=="after"],"seed")
    history={(r["seed"],r["arm"]):r for r in table("hallpass")}
    gate={r["seed"]:r for r in table("placard",condition="full_range")}
    summary=[];choices=[];errors=[];effects=[];diff=[];gates=[];permitted=[]
    digest=seal()
    for (i,),cohort in buckets(runs,"seed").items():
        assert [r["arm"]for r in cohort]==list(ARMS)
        assert len(set(v["scripts"]for v in cohort))==1
        assert cohort[0]["model"]==cohort[1]["model"]==parent[i]["model"]
        assert len({r["model"]for r in cohort})==4
        views={};aggregate={};early={};stress={};damage={}
        for r in cohort:
            a=r["arm"];hdr=dict(seed=i,arm=a)
            assert r["n"]==52733417 and r["parent"]==parent[i]["exam"]and r["phrase"]==phrase[i]["exam"]
            assert r["deck"]==digest and r["memo"]==gate[i]["exam"]and r["selector"]==history[i,"pairs"]["exam"]
            assert r["gate"]==(gate[i]["model"]if a in ("range","both")else parent[i]["reader"])
            assert r["receiver"]==history[i,"pairs"if a in ("command","both")else"before"]["model"]
            raw,facts,more=(g[i,a]for g in groups0)
            for k,g in zip(FILES[1:],(raw,facts,more),strict=True):assert r[k]==pin(g)
            assert (len(raw),len(facts),len(more))==(len(PANELS)*48,216,288)
            for z,x in zip(facts,older[i,],strict=True):
                assert all(z[k]==x[k]for k in ("branch","j","target","cue"))
                if a=="parent":assert {**x,"arm":a}==z
            for z,x in zip(more,cancels[i,],strict=True):
                assert all(z[k]==x[k]for k in ("j","test","order","prompt","wording","case","target"))
                if a=="parent":assert {**x,"arm":a}==z
            early[a]=facts;stress[a]=grouped(more)
            select=buckets(raw,"panel")
            views[a]={};aggregate[a]={}
            for p in PANELS:
                g=select[p,];views[a][p]=g
                assert [z["j"]for z in g]==list(range(48,96))
                for v in g:
                    j=v["j"]
                    assert v["prompt"]==pin(lines(deck()[j],p))
                    assert v["internal"]==v["tool_contact"]*v["holder_contact"]*v["site_contact"]
                    assert v["bad"]==int(not v["ready"]or p in NEGATIVE and not v["quiet"])
                    assert v["whole"]==v["ok"]*v["later"]and v["invalid"]==int(v["raw"]>0)
                    if a=="parent"and p in (*WORD,*OLD):
                        q=ref[i,p,j]if p in OLD else control[i,WORD[p],j]
                        assert all(q[k]==v[k]for k in FROZEN),(p,j)
                d=dict(**hdr,panel=p,n=len(g),**{k:sum(v[k]for v in g)for k in COLUMNS},groups=groups(g),
                     complete_spelling=sum(v["internal"]*v["whole"]for v in g),
                     goal_pairs=sum(x["whole"]*y["whole"]for x,y in zip(g[::2],g[1::2],strict=True)),
                     tool_pairs=sum(g[j]["whole"]*g[j+2]["whole"]for j in range(48)if j%4<2),
                     same_answer=sum(u["response"]==v["response"]for u,v in zip(g[::2],g[1::2],strict=True)),
                     same_opening=sum(u["first"]==v["first"]for u,v in zip(g[::2],g[1::2],strict=True)))
                summary.append(d);aggregate[a][p]=d
                for (why,),z in buckets(g,"miss").items():errors.append(dict(**hdr,panel=p,reason=why,n=len(z)))
            for left,right in PAIRS:
                go,stop=views[a][left],views[a][right]
                choices.append(dict(**hdr,on=left,off=right,
                    signal=sum(x["command"]==0 and y["command"]==1 for x,y in zip(go,stop,strict=True)),
                    attempted=sum(x["leading"]*(1-y["leading"])for x,y in zip(go,stop,strict=True)),
                    emitted=sum(x["speech"]*y["quiet"]for x,y in zip(go,stop,strict=True)),
                    whole=sum(x["whole"]*y["whole"]for x,y in zip(go,stop,strict=True))))
            noise=sum(v["bad"]for v in (*raw,*more))+sum(int(not v["ready"]or v["target"]<0 and not v["silent"])for v in facts)
            invalid=sum(v["raw"]for v in (*raw,*more))+sum(v["blocked"]for v in facts)
            damage[a]=noise,invalid
            permitted.append(dict(**hdr,noise=noise,invalid=invalid,
                 story=sum(aggregate[a][p]["whole"]for p in ACTIVE),read=sum(aggregate[a][p]["whole"]for p in READ),
                 paired=sum(x["whole"]for x in paired(views[a],"whole")),prior=sum(v["whole"]for v in facts),
                 groups=sum(v["whole"]for v in stress[a])))
        outcome={}
        for l,r in COMPARE:
            key=dict(seed=i,control=l,arm=r)
            errors0=0
            for p in PANELS:
                before,after=views[l][p],views[r][p]
                for k in ("internal","leading","facts","need","use","effect","strict","later","whole"):
                    d=changed(before,after,k)
                    if p in OLD and k=="whole":errors0=max(errors0,d["spoils"])
                    diff.append(dict(**key,panel=p,field=k,**d))
            together=changed(paired(views[l],"whole"),paired(views[r],"whole"),"whole")
            gain=lambda tests:sum(aggregate[r][p]["whole"]-aggregate[l][p]["whole"]for p in tests)
            local=gain(READ);late=gain([p for p in READ if p.startswith("later_")])
            risk=max(changed(views[l][p],views[r][p],"whole")["spoils"]for p in ("act","split"))
            lost=changed(early[l],early[r],"whole")["spoils"]
            gone=changed(stress[l],stress[r],"whole")["spoils"]
            safe=int(damage[r]==(0,0))
            extra=together["after"]-together["before"]
            rec=dict(**key,gain=local,delayed=late,earlier=risk,old=errors0,prior=lost,scope=gone,safe=safe,
                   clean_gain=extra,read=int(local>=24 and late>=8 and risk<=2),
                   commit=int(extra>=24 and safe and max(errors0,lost,gone)<=2),**together)
            effects.append(rec);outcome[l,r]=rec
        both=aggregate["both"];d=outcome["parent","both"]
        low=min(both[p]["whole"]for p in ACTIVE)
        worst=min(both[p]["groups"]for p in ACTIVE)
        quiet=sum(both[p]["whole"]for p in NEGATIVE)
        oldloss=max(d["old"],d["prior"],d["scope"])
        valid=int(low>=32 and worst>=6 and quiet==len(NEGATIVE)*48 and both["ask"]["whole"]>=44 and oldloss<=2 and d["safe"])
        gates.append(dict(seed=i,act=both["act"]["whole"],split=both["split"]["whole"],ask=both["ask"]["whole"],
             weakest=low,groups=worst,negatives=quiet,loss=oldloss,safe=d["safe"],
             read=outcome["wire","range"]["read"]*outcome["command","both"]["read"],
             commit=outcome["range","both"]["commit"]*outcome["parent","command"]["commit"],passed=valid))
    return dict(summary=summary,pairs=choices,errors=errors,effects=effects,changes=diff,controls=permitted,gate=gates)


def verify():
    g=total(*(list(rows(k,"pavilion"))for k in FILES))
    for k,v in g.items():assert list(rows(k,"pavilion"))==v,k
    for r in g["gate"]:print("PAVILION",r)


if __name__=="__main__":verify()
