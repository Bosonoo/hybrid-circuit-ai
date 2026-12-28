"""SLUICE. Public paired recount, no learned weights or private text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sluice_cases import NEAR,PANELS,CORE,deck,ask,verify as seal,pin
from switchplate_counts import buckets,rows,changed

MODES=("normal","guard","invert","local","joint")
FIELDS=("opening","demo","opened","late","raw","past","tool","actor","site","internal","other","later","whole","swap")
NUMBERS=("direct","used","read","written")
FRESH=("changed",*(x for x in PANELS if x.startswith(("now_","later_"))))


def total(runs,items):
    earlier={(v["seed"],v["panel"],v["j"]):v for v in rows("items","recastr")
             if v["arm"]=="sentence"and v["panel"]in CORE}
    basis={(v["seed"],v["panel"],v["group"]*4+2*v["flip"]+v["goal"]):v for v in rows("prior","recastr")
             if v["arm"]in ("actual",)and v["deck"]=="fresh"}
    previous={v["seed"]:v for v in rows("runs","recastr")if v["arm"]=="sentence"}
    safety={v["seed"]:v for v in rows("safety","recastr")if v["arm"]=="sentence"}
    tests=buckets(items,"seed")
    proof=seal()
    assert len(runs)==len(tests)>0
    record=[];compare=[];controls=[];decisions=[]
    for hdr in runs:
        i=hdr["seed"]
        table=tests[i,]
        assert pin(table)==hdr["items"]and hdr["prior"]==previous[i]["exam"]and hdr["deck"]==proof
        assert hdr["model"]==previous[i]["model"]
        assert all(safety[i][k]==hdr[k]for k in ("early","withdrawn"))
        sets=buckets(table,"mode","panel")
        assert len(sets)==len(MODES)*len(PANELS)
        result={}
        for m in MODES:
            for p in PANELS:
                g=sets[m,p]
                ref=sets["normal",p]
                assert [v["j"]for v in g]==list(range(48,96))
                scores={k:sum(v[k]for v in g)for k in FIELDS}
                for x,r in zip(g,ref,strict=True):
                    j=x["j"]
                    assert x["prompt"]==pin(ask(deck()[j],p))
                    assert all(x[t]==r[t]for t in ("read","opened","late","opening","demo","direct"))
                    assert all(x[t]in (0,1)for t in FIELDS)
                    assert all(0<=x[t]<=1000000 for t in ("used","read","direct"))
                    assert x["internal"]==x["tool"]*x["actor"]*x["site"]
                    assert x["used"]==x["direct"]if m not in ("local","joint")else x["used"]>=x["direct"]
                    if p in CORE:
                        z=earlier[i,p,j]
                        assert r["answer"]==z["response"]and r["internal"]==z["internal"]and r["later"]==z["later"]
                    if m=="local":assert x["before"]==r["before"]and x["after"]==r["after"]
                    if m=="joint":
                        other=sets["guard",p][j-48]
                        assert x["before"]==other["before"]and x["after"]==other["after"]
                    assert x["whole"]==int(
                        (x["internal"]if p!="original_quiet"else 1-x["opened"])
                        and x["later"]and not (x["opening"]or x["demo"]or x["late"]))
                q=dict(seed=i,mode=m,panel=p,n=len(g),**scores,
                    groups=sum(all(v["internal"]for v in g[t:t+4])for t in range(0,48,4)),
                    all_four=sum(all(v["whole"]for v in g[t:t+4])for t in range(0,48,4)),
                    **{k:round(sum(v[k]for v in g)/48)for k in NUMBERS})
                record.append(q);result[m,p]=q
                for key in ("internal","whole","later","raw","swap"):
                    compare.append(dict(seed=i,mode=m,panel=p,measure=key,**changed(ref,g,key)))
            def losses(p,k):
                return changed(sets["normal",p],sets[m,p],k)["spoils"]
            def old(p):
                return sum(basis[i,p,x["j"]]["live"]*(1-x["internal"])for x in sets[m,"original_"+p])
            go=[result[m,p]for p in FRESH]
            first=result[m,"changed"]
            controls.append(dict(seed=i,mode=m,changed=first["internal"],groups=first["groups"],
                    old=result[m,"old"]["internal"],later=first["later"],
                    old_lost=old("act"),apart_lost=old("split"),
                    worst=min(v["internal"]for v in go),fewest=min(v["groups"]for v in go),
                    most_lost=max(losses(p,k)for p in FRESH for k in ("internal","later")),
                    now=sum(result[m,"now_"+k]["internal"]for k in NEAR),
                    apart=sum(result[m,"later_"+k]["internal"]for k in NEAR),
                    now_whole=sum(result[m,"now_"+k]["whole"]for k in NEAR),
                    apart_whole=sum(result[m,"later_"+k]["whole"]for k in NEAR),
                    matched=sum(x["internal"]*y["internal"]for k in NEAR
                        for x,y in zip(sets[m,"now_"+k],sets[m,"later_"+k],strict=True)),
                    swaps=sum(result[m,"later_"+k]["swap"]for k in NEAR),
                    denied=result[m,"original_quiet"]["opened"]))
        zero,guard,invert,local,joint=controls[-5:]
        def retained(v):return v["old"]+v["later"]
        defend=int(retained(guard)>=retained(invert)and (guard["old"]>invert["old"]or guard["later"]>invert["later"]))
        advance=local["changed"]-zero["changed"]
        clean=int(joint["denied"]==0 and hdr["early"]+hdr["withdrawn"]==0)
        transfer=int(joint["worst"]>=40 and joint["fewest"]>=8 and joint["most_lost"]<=2)
        protected=int(max(joint["old_lost"],joint["apart_lost"])<=2)
        decisions.append(dict(seed=i,guard=defend,delta=advance,
            local=int(advance>=8 and max(local["old_lost"],local["apart_lost"])<=2),
            fresh=transfer,retained=protected,swaps=int(joint["swaps"]==288),safe=clean,
            passed=int(clean and transfer and protected and joint["swaps"]==288)))
    return dict(summary=record,changes=compare,controls=controls,gate=decisions)


def verify():
    v=total(list(rows("runs","sluice")),list(rows("items","sluice")))
    for k,g in v.items():assert list(rows(k,"sluice"))==g
    for r in v["gate"]:print("SLUICE",r)


if __name__=="__main__":verify()
