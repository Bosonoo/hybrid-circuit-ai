"""CLOSEWORD. Rebuild the bridge and punctuation contrasts without Torch."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from closeword_cases import deck,pin,modes,LEADS,SURFACES,PANEL,CUTS,BRIDGES
from pivot_counts import strict
from loom_counts import buckets,rows


def compare(r,old,new):
    n=len(old)
    assert n==len(new)==96
    fixes=sum(x<y for x,y in zip(old,new,strict=True))
    loss=sum(x>y for x,y in zip(old,new,strict=True))
    return dict(**r,n=n,before=sum(old),after=sum(new),repaired=fixes,spoiled=loss,gain=fixes-loss)


def total(runs,items):
    ref=buckets((r for r in rows("items","vignette")if r["arm"]=="quick"),"seed")
    parent=buckets((r for r in rows("items","fullspan")if r["arm"]=="full_quick"),"seed")
    versions={r["seed"]:r for r in rows("runs","vignette")if r["arm"]=="quick"}
    previous={r["seed"]:r for r in rows("runs","fullspan")if r["arm"]=="full_quick"}
    records=buckets(items,"seed")
    checks=[];panels=[];contrasts=[];gates=[]
    assert records and len(records)==len(runs)and set(records)=={(r["seed"],)for r in runs}
    prompts=deck()
    oldkeys=("first","second","mass","total","strongest","other")
    nums=(*oldkeys,"r0","r1","punct0","punct1","read0","read1","entered","length","extra")
    for run in runs:
        i=run["seed"]
        whole=records[i,]
        assert run["items"]==pin(whole)and run["deck"]==pin(prompts)
        assert run["current"]==versions[i]["exam"]and run["before"]==previous[i]["exam"]
        old=parent[i,]
        lookup={(v["j"],v["side"],v["panel"]):v for v in ref[i,]}
        assert len(old)==3096 and len(lookup)==480
        assert len(whole)==18816
        work=buckets(whole,"surface","lead","panel","bridge","cut")
        by={}
        for (surface,lead,panel,bridge,cut),block in work.items():
            assert len(block)==96 and len({(v["j"],v["side"])for v in block})==96
            picks=[]
            valid=[]
            for r in block:
                k=r["index"]
                a,b,d,p,m,u,*_=prompts[k]
                assert (r["j"],r["side"],lead,panel,bridge,r["source"])==(a,b,d,p,m,u)
                assert r["case"]==pin(prompts[k])and cut in modes(prompts[k])
                v=strict(r)
                assert v==r["chosen"]
                picks.append(v)
                if cut!="normal":continue
                if (surface,lead)==("before","original")and bridge in ("first","then"):
                    origin=old[u]
                    base=strict(origin)
                    left,right=origin["read0"],origin["read1"]
                    assert origin["length"]==r["length"]and origin["panel"]==panel
                elif (surface,lead)==("current","small")and bridge in ("first","finally"):
                    origin=lookup[a,b,panel]
                    base=origin["chosen"]
                    left,right=origin["level0"],origin["level1"]
                    assert origin["tokens"]==r["length"]
                else:continue
                errors=[abs(origin[q]-r[q])for q in oldkeys]
                errors.extend((abs(left-r["read0"]),abs(right-r["read1"])))
                valid.append((base!=v,origin["winner"]!=r["winner"],max(errors)))
            key=dict(seed=i,surface=surface,lead=lead,panel=panel,bridge=bridge,cut=cut)
            if valid:
                assert len(valid)==96
                checks.append(dict(**key,n=96,different=sum(q[0]for q in valid),winner=sum(q[1]for q in valid),
                                  max_error=max(q[2]for q in valid)))
            by[surface,lead,panel,bridge,cut]=picks
            assert [r["side"]for r in block]==[0,1,2,3]*24
            groups=sum(all(picks[x:x+4])for x in range(0,96,4))
            panels.append(dict(**key,n=96,correct=sum(picks),groups=groups,
                           **{k:round(sum(r[k]for r in block)/96)for k in nums}))
        for s in SURFACES:
            for l in LEADS:
                for p in PANEL:
                    def item(name,cut="normal"):return by[s,l,p,name,cut]
                    for f,t in (("finally","then"),("finally","finally_dot"),("now","now_dot"),
                                ("then_comma","then"),("finally","short"),("finally","end")):
                        contrasts.append(compare(dict(seed=i,surface=s,lead=l,panel=p,old=f,new=t),item(f),item(t)))
                    for base in ("then","finally"):
                        for v in CUTS[1:]:
                            contrasts.append(compare(dict(seed=i,surface=s,lead=l,panel=p,old=base,new=v),
                                                     item(base),item(base,v)))
        def lookup_result(panel,bridge,end,field="gain"):
            row,=[v for v in contrasts if v["seed"]==i and v["surface"]=="current"and v["lead"]=="small"
                  and v["panel"]==panel and v["old"]==bridge and v["new"]==end]
            return row[field]
        switch=lookup_result("switch","finally","then")
        same=lookup_result("same","finally","then")
        mark=int(all(lookup_result(p,b,b+"_dot")>=24 for p in ("same","switch")for b in ("finally","now")))
        routes={cut:int(lookup_result("switch","finally",cut,"repaired")>=24 and
                    lookup_result("same","finally",cut,"spoiled")<=2)for cut in CUTS[1:]}
        errors=sum(q["different"]for q in checks if q["seed"]==i)
        gates.append(dict(seed=i,switch=switch,same=same,bridge=int(switch>=24 and same>=12),
                           punctuation=mark,**routes,disagreement=errors))
    assert len(checks)==8*len(runs)
    return dict(reference=checks,panels=panels,contrasts=contrasts,gate=gates)


def verify():
    q=total(*(list(rows(k,"closeword"))for k in ("runs","items")))
    for k,v in q.items():assert list(rows(k,"closeword"))==v,k
    for r in q["gate"]:print("CLOSEWORD",r)


if __name__=="__main__":verify()
