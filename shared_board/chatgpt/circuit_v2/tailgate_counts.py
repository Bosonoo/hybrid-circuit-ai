"""TAILGATE. Internal decisions and paired harms, including the zero-change calibration."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_counts import deck,pin,validate,DECK,TRIALS,rows,buckets,fours,changed,COLUMNS


from tailgate_cases import KINDS,cases


def total(runs,items,history,curve,extras):
    assert runs and validate()==DECK
    out=[];direct=[];pairs=[];results=[]
    items0=buckets(items,"seed","course")
    earlier=buckets(history,"seed","course")
    graphs=buckets(curve,"seed","course")
    ref=[r for r in rows("items","switchplate")if r["course"]=="guide"and r["arm"]=="both"]
    src=[r for r in rows("history","switchplate")if r["course"]=="guide"]
    bank=buckets(ref,"seed")
    archive=buckets(src,"seed")
    sides=[]
    new=buckets(extras,"seed","course")
    for (i,),duo in buckets(runs,"seed").items():
        assert [q["course"]for q in duo]==["mean","first","last"]
        for key in ("source","start","old","origin"):
            assert len({v[key]for v in duo})==1
        arm={"guide":bank[i,]};old={"guide":archive[i,]}
        for r in duo:
            a=r["course"];key=i,a
            arm[a]=items0[key];old[a]=earlier[key]
            assert pin(new[key])==r["extras"]
            for x,(p,j,active,quiet)in zip(new[key],cases(),strict=True):
                assert (p,j,pin(active),pin(quiet))==(x["panel"],x["j"],x["ordinary"],x["denied"])
                assert x["pair"]==x["use"]*x["exact"]*(1-x["incorrect"])
            for p in KINDS:
                seq=[r0 for r0 in new[key]if r0["panel"]==p]
                assert len(seq)==48
                sides.append(dict(seed=i,course=a,panel=p,**{k:sum(u[k]for u in seq)for k in
                   ("use","hold","exact","incorrect","kept","pair")}))
            assert r["adjust"]==195 and r["replay"]==10
            assert pin(arm[a])==r["items"]and pin(old[a])==r["prior"]and pin(graphs[key])==r["curve"]
        for a,vals in arm.items():
            assert len(vals)==864 and len(old[a])==264
            fields=dict(seed=i,course=a)
            previous=sum(int(v["use"]or v["hold"])for v in old[a])
            reg=buckets(vals,"panel","deck")
            totals={}
            for label in ("seen","fresh"):
                groups={}
                for p in TRIALS:
                    block=reg[p,label];assert len(block)==48
                    for r in block:
                        j=r["group"]*4+2*r["flip"]+r["goal"]
                        assert r["request"]==pin(deck()[j][-1][p])and r["arm"]=="both"
                        right=r["correct"]if p!="quiet"else 1-r["opened"]
                        assert r["whole"]==right*r["later"]*(1-r["earlier"])*(1-r["unexpected"])
                    count={k:sum(v[k]for v in block)for k in COLUMNS}
                    groups[p]=fours(block,"whole")
                    out.append(dict(**fields,deck=label,panel=p,**count,quartets=sum(groups[p])))
                joint=sum(u*v for u,v in zip(groups["ask"],groups["act"],strict=True))
                totals[label]=dict(joint=joint,**{p:sum(groups[p])for p in TRIALS})
                direct.append(dict(**fields,deck=label,**totals[label]))
            def count(p,k):return sum(v[k]for v in vals if v["panel"]==p)
            stray=sum(v["unexpected"]+v["earlier"]for v in vals)
            visits=totals["fresh"]["joint"]
            choice=totals["fresh"]["switch"]
            quiet=count("quiet","opened")
            saved=count("quiet","whole")
            minimum=min(count(k,"opened")for k in ("ask","act"))
            if a=="guide":baseline=visits
            ok=int(not quiet and not previous and not stray and minimum>=95 and visits>=baseline and choice>=6 and saved==96)
            results.append(dict(**fields,old=previous,other=stray,withdraw=quiet,saved=saved,
                      live_min=minimum,stopped=192-count("act","opened")-count("ask","opened"),
                      joint=visits,lost=baseline-visits,switch=choice,screen=ok))
            detail=[u for u in sides if u["seed"]==i and u["course"]==a]
            results[-1].update(errors=sum(u["incorrect"]for u in detail)if detail else -1,
                minimum=min((u["pair"]for u in detail),default=-1),
                strong=int(ok and len(detail)==4 and all(u["incorrect"]==0 and u["pair"]>=40 for u in detail)))
        for a,b in (("guide","mean"),("mean","first"),("mean","last"),("first","last")):
            assert all(x["request"]==y["request"]for x,y in zip(arm[a],arm[b],strict=True))
            for p in TRIALS:
                x,y=([r for r in arm[k]if r["panel"]==p]for k in (a,b))
                for col in ("whole","correct","opened","later"):
                    pairs.append(dict(seed=i,before_arm=a,after_arm=b,panel=p,measure=col,**changed(x,y,col)))
    return dict(summary=out,groups=direct,gate=results,paired=pairs,sides=sides)


def verify():
    table=total(*(list(rows(k,"tailgate"))for k in ("runs","items","history","curve","extras")))
    for k,v in table.items():assert v==list(rows(k,"tailgate")),k
    for r in table["gate"]:print("TAILGATE",r)


if __name__=="__main__":verify()
