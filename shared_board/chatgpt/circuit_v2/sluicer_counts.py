"""SLUICER. Public paired recount, no learned weights or private text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sluice_cases import NEAR,PANELS,CORE,deck,ask,verify as seal,pin
from switchplate_counts import buckets,rows,changed

MODES=("local","joint","opening","rest","wide","site","reverse")
FIELDS=("opening","demo","opened","late","raw","past","tool","actor","site","internal","other","later","whole","swap")
NUMBERS=("direct","used","read","written",*(a+"_"+k for a in ("account","transfer")for k in ("primary","hold","sent","kept")))
FRESH=("changed",*(x for x in PANELS if x.startswith(("now_","later_"))))


def total(runs,items):
    earlier={(v["seed"],v["mode"],v["panel"],v["j"]):v for v in rows("items","sluice")
             if v["mode"]in ("local","joint")}
    basis={(v["seed"],v["panel"],v["group"]*4+2*v["flip"]+v["goal"]):v for v in rows("prior","recastr")
             if v["arm"]in ("actual",)and v["deck"]=="fresh"}
    previous={v["seed"]:v for v in rows("runs","sluice")}
    stems=[]
    tests=buckets(items,"seed")
    proof=seal()
    assert len(runs)==len(tests)>0
    record=[];compare=[];controls=[];decisions=[]
    for hdr in runs:
        i=hdr["seed"]
        table=tests[i,]
        assert pin(table)==hdr["items"]and hdr["prior"]==previous[i]["exam"]and hdr["deck"]==proof
        assert hdr["model"]==previous[i]["model"]
        assert all(previous[i][k]==hdr[k]for k in ("early","withdrawn"))
        sets=buckets(table,"mode","panel")
        assert len(sets)==len(MODES)*len(PANELS)
        result={}
        for m in MODES:
            for p in PANELS:
                g=sets[m,p]
                ref=sets["local",p]
                assert [v["j"]for v in g]==list(range(48,96))
                scores={k:sum(v[k]for v in g)for k in FIELDS}
                for x,r in zip(g,ref,strict=True):
                    j=x["j"]
                    assert x["prompt"]==pin(ask(deck()[j],p))
                    assert all(x[t]==r[t]for t in ("read","opened","late","opening","demo","direct"))
                    assert all(x[t]in (0,1)for t in FIELDS)
                    assert all(0<=x[t]<=1000000 for t in ("used","read","direct"))
                    assert x["internal"]==x["tool"]*x["actor"]*x["site"]
                    assert x["used"]>=x["direct"]
                    if m in ("local","joint"):
                        z=earlier[i,m,p,j]
                        assert all(x[k]==z[k]for k in ("answer","before","anchor","after",*FIELDS))
                    if m in ("opening","rest"):
                        k="joint"if m=="opening"else"local"
                        t=sets[k,p][j-48]
                        assert x["before"]==t["before"]
                        if len(ask(deck()[j],p))==1:
                            assert x["anchor"]==t["anchor"]and x["answer"]==t["answer"]
                    for a in ("account","transfer"):
                        assert all(x[a+"_"+k]==r[a+"_"+k]for k in ("primary","hold","sent"))
                        assert 0<=x[a+"_kept"]<=x[a+"_sent"]+10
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
                return changed(sets["local",p],sets[m,p],k)["spoils"]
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
        base,guard,front,rest,wide,site,reverse=controls[-7:]
        for row in (wide,site,reverse):
            m=row["mode"]
            clean=int(row["denied"]==hdr["early"]==hdr["withdrawn"]==0)
            protected=int(row["old"]>=46 and max(row["old_lost"],row["apart_lost"])<=2)
            fresh=int(row["worst"]>=40 and row["fewest"]>=8 and row["most_lost"]<=2)
            against=row["apart"]-reverse["apart"]
            decisions.append(dict(seed=i,mode=m,retained=protected,safe=clean,transfer=fresh,
                advantage=against,swaps=int(row["swaps"]==288),
                passed=int(fresh and clean and protected and row["swaps"]==288 and(m!="wide"or against>=24))))
        for name in ("all",*NEAR):
            def col(m):
                return [z["internal"]for a in NEAR if name in (a,"all")for z in sets[m,"later_"+a]]
            values=[col(m)for m in MODES]
            local,joint,open_only,after_only=values[:4]
            lost=sum(x and not y for x,y in zip(local,joint))
            back=sum(x and not y and w for x,y,w in zip(local,joint,open_only))
            stems.append(dict(seed=i,form=name,cases=len(local),**{k:sum(v)for k,v in zip(MODES,values)},
                lost=lost,back=back,new_lost=sum(x and not w for x,w in zip(joint,open_only)),
                also_lost=sum(x and y and not w for x,y,w in zip(local,joint,open_only)),
                pressure=int(lost>0 and 4*back>=3*lost)))
    return dict(stages=stems,summary=record,changes=compare,controls=controls,gate=decisions)


def verify():
    v=total(list(rows("runs","sluicer")),list(rows("items","sluicer")))
    for k,g in v.items():assert list(rows(k,"sluicer"))==g
    for r in v["gate"]:print("SLUICER",r)


if __name__=="__main__":verify()
