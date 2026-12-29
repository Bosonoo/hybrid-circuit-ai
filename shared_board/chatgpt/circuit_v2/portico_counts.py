"""PORTICO. Count effects of giving the selector access to its local context."""
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import subtext_counts as earlier
from subtext_counts import (fc,deck,rows,pin,STYLES,contrast,PANEL,route,fresh,RAW,third,of,accept)
TRAIN=("sum","joint","offset")
CUTS=("cut","misplaced")
ALL=("local",*TRAIN,*CUTS)
MODES=("direct","original","control",*TRAIN)
TESTS=(("local","joint"),("local","sum"),("local","offset"),("offset","joint"),("sum","joint"),
       ("joint","cut"),("joint","misplaced"))


def route_id(a):return "control"if a=="local"else a


def same_source(t):
    wanted={r["seed"]for r in t["runs"]}
    for k,label,skip in (("items","mode",()),("queries","mode",()),("turns","mode",("activity",)),
                         ("opposed","mode",("choices",)),("commands","arm",()),("quotes","arm",()),("extra","arm",())):
        old=[r for r in rows(k,"subtext")if r["seed"]in wanted and r[label]=="indirect"]
        new=[r for r in t[k]if r[label]==("local"if k in ("quotes","extra")else "control")]
        assert old
        for x,y in zip(old,new,strict=True):
            assert x.keys()==y.keys()
            assert all(x[n]==y[n]for n in x if n not in (*skip,label)),k
    base={r["seed"]:r for r in rows("fits","subtext")if r["arm"]=="indirect"}
    for t0 in t["fits"]:
        u=base[t0["seed"]]
        assert u["file"]==t0["local"]
        for k in ("initial","order","practice","paths","reviews","material","base","commands","subtext",
                  "pieces","revised_words","revised_pieces","previous_words","parent_words"):
            assert u[k]==t0[k]


def effects(before,after):
    done,wait,valid,_=before
    new,silent,opened,_=after
    metrics={}
    for f in (*fresh.FAMILIES,"all"):
        x,y=of(done,f),of(new,f)
        a,b=of(wait,f),of(silent,f)
        r,s=of(valid,f),of(opened,f)
        metrics.update({f+"_"+k:v for k,v in dict(gain=len(y)-len(x),repaired=len(y-x),
          spoiled=len(x-y),introduced=len(b-a),removed=len(a-b),allowed=len(s-r),lost=len(r-s)).items()})
    return metrics


def useful(test,kept,new_errors,mixed_lost):
    old,prior,started,_=test["local"]
    new,wait,valid,_=test["joint"]
    good=int(len(new)>=len(old)+8 and len(of(new,"indirect"))>=len(of(old,"indirect"))+4 and
             len(new)>=len(test["offset"][0])+4 and len(new)>=len(test["sum"][0])and
             len(of(new,"positive"))>=len(of(old,"positive")))
    safe=int((len(wait)*4<=3*len(prior)and (len(prior)-len(wait)>=4 or not prior))
              and len(started-valid)<=2 and not new_errors and mixed_lost<=2)
    return good,safe,int(safe and good and kept)


def total(table):
    same_source(table)
    with patch.multiple(route,ARMS=TRAIN,MODES=MODES,STEPS=4096):
        path=route.total({k:table[k]for k in route.RAW})
    out=defaultdict(list,path)
    assert [r["seed"]for r in table["runs"]]==[r["seed"]for r in table["readers"]]
    info=fresh.audit()
    for z in table["readers"]:
        i=z["seed"]
        original=[r for r in table["quotes"]if r["seed"]==i]
        added=[r for r in table["extra"]if r["seed"]==i]
        assert len(original)==171*len(ALL)and pin(original)==z["quotes"]
        assert len(added)==24*len(ALL)and pin(added)==z["extra"]and z["test"]==info["test"]
        for fit in table["fits"]:
            if fit["seed"]!=i:continue
            entry,=[r for r in info["lessons"]if r[:2]==[i,"indirect"]]
            assert entry[2:4]==[fit["commands"],fit["revised_words"]]
            assert fit["pieces"]-fit["parent_words"]==8*(fit["revised_words"]-fit["previous_words"])
        with patch.object(earlier,"ALL",ALL):checks=earlier.outcomes(i,original)
        test={};prior={}
        for a in ALL:
            for p,study in zip(PANEL,(deck.prior,deck),strict=True):
                old,groups,wrong,rates,detail,_=checks[p,a]
                novel=sum(q[-1]=="new"for q in groups)
                worst=min(sum(t[0]==m for t in groups)for m in study.FRAMES)
                original=min(sum(t[0]==m for t in old)for m in STYLES)
                prior[p,a]=int(len(groups)>=108 and novel>=36 and worst>=9 and min(rates)>=912 and
                               not wrong and len(old)>=66 and original>=20)
                out["audition"].append(dict(seed=i,arm=a,panel=p,old=len(old),novel=novel,worst=worst,
                       groups=len(groups),quiet=sum(t[0]=="confirm"for t in wrong),
                       period=rates[0],comma=rates[1],passed=prior[p,a]))
            test[a]=third([r for r in added if r["arm"]==a])
            done,wait,valid,detail=test[a]
            for scene in detail:out["cases"].append(dict(seed=i,arm=a,**scene))
            for name in (*fresh.FAMILIES,"all"):
                fields=of(done,name)
                t=[r for r in detail if r["family"]==name or name=="all"]
                out["families"].append(dict(seed=i,arm=a,category=name,n=len(t),groups=len(fields),
                    quiet=len(of(wait,name)),valid=len(of(valid,name)),other=sum(x["other"]for x in t),
                    ranked=sum(x["role_ranked"]for x in t),opposite=sum(x["role_pairs"]for x in t)))
        for b,a in TESTS:
            tag=dict(seed=i,base=b,arm=a)
            out["effects"].append(dict(**tag,**effects(test[b],test[a])))
            kept=True
            for p in PANEL:
                gap=contrast(checks[p,b],checks[p,a])
                out["changes"].append(dict(**tag,panel=p,**gap))
                kept=kept and gap["gain"]>=0 and gap["new"]>=0
            if (b,a)!=TESTS[0]:continue
            score=next(q for q in path["gates"]if q["seed"]==i and q["mode"]==route_id(a))
            harms=next(q for q in path["harm"]if (q["seed"],q["mode"],q["ref"])==(i,route_id(a),route_id(b)))
            voices=int(all(prior[p,a]for p in PANEL))
            paths=int(score["absolute"]and score["retained"]and not score["unsafe"]and score["held"]>=66
                      and score["worst"]>=20 and score["reply"]>=23)
            better,safe,ok=useful(test,kept,harms["unsafe_gain"],harms["mixed_lost"])
            absolute=accept(*test[a][:3])
            out["verdict"].append(dict(**tag,better=better,safe=safe,new=absolute,
                  early=voices,route=paths,mixed=score["mixing"],lost=harms["mixed_lost"],gained=harms["mixed_gain"],
                  danger=score["unsafe"],introduced=harms["unsafe_gain"],removed=harms["unsafe_lost"],
                  retained=int(kept),useful=ok,passed=ok*absolute*voices*paths))
    return out


def verify():
    t={k:list(rows(k,"portico"))for k in RAW}
    for k,v in total(t).items():assert v==list(rows(k,"portico")),k
    for v in rows("verdict","portico"):print("PORTICO",*v.values())


if __name__=="__main__":verify()
